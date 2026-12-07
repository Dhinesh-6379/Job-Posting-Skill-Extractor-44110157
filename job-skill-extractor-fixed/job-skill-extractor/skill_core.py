"""Core logic: synonym normalisation, skill verification (the critical AI rule), Groq calls."""
import json
import re
import time
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"
DEFAULT_MODEL = "openai/gpt-oss-120b"

# canonical name -> aliases that may appear in a description.
# Aliases of length <= 2 are matched case-sensitively (avoids "go", "r", "ml" noise in prose).
SYNONYMS = {
    "JavaScript": ["JS", "javascript", "ecmascript"],
    "TypeScript": ["TS", "typescript"],
    "Python": ["python", "python3"],
    "Java": ["java"],
    "Go": ["Go", "golang"],
    "R": ["R"],
    "SQL": ["sql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb", "mongo"],
    "Machine Learning": ["ML", "machine learning"],
    "Deep Learning": ["DL", "deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "Artificial Intelligence": ["AI", "artificial intelligence"],
    "Generative AI": ["generative ai", "genai", "gen ai"],
    "Large Language Models": ["llm", "llms", "large language model"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "TensorFlow": ["tensorflow", "tf"],
    "PyTorch": ["pytorch", "torch"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Statistics": ["statistics", "statistical analysis", "stats"],
    "Data Visualization": ["data visualization", "data visualisation", "dataviz"],
    "Excel": ["excel", "ms excel", "microsoft excel"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "React": ["react", "reactjs", "react.js"],
    "Redux": ["redux"],
    "Node.js": ["node.js", "nodejs", "node js"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "Spring Boot": ["spring boot", "springboot"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "REST APIs": ["rest api", "restful api", "restful", "rest"],
    "Microservices": ["microservices", "microservice"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "Terraform": ["terraform"],
    "Jenkins": ["jenkins"],
    "CI/CD": ["ci/cd", "cicd", "continuous integration"],
    "Linux": ["linux"],
    "Git": ["git", "github"],
    "JIRA": ["jira"],
    "Agile": ["agile", "scrum"],
    "Requirements Gathering": ["requirements gathering", "requirement gathering"],
    "MLOps": ["mlops"],
    "Communication": ["communication", "communicate"],
    "Teamwork": ["teamwork", "team player", "collaboration"],
    "Problem Solving": ["problem solving", "problem-solving"],
    "Leadership": ["leadership"],
    "Time Management": ["time management"],
    "Attention to Detail": ["attention to detail", "detail-oriented"],
    "Stakeholder Management": ["stakeholder management"],
    "Critical Thinking": ["critical thinking"],
}

ALIAS_TO_CANON = {}
for _canon, _aliases in SYNONYMS.items():
    ALIAS_TO_CANON[_canon.lower()] = _canon
    for _a in _aliases:
        ALIAS_TO_CANON[_a.lower()] = _canon


class ExtractionError(Exception):
    """Raised when the LLM call fails or returns unusable output."""


def normalise(raw: str) -> str:
    """Map a raw skill (e.g. 'js', 'ML') to its canonical name; keep unknown skills as written."""
    cleaned = re.sub(r"\s+", " ", str(raw)).strip(" .,;:-\u2022*")
    return ALIAS_TO_CANON.get(cleaned.lower(), cleaned)


def _term_in_text(term: str, text: str) -> bool:
    parts = [re.escape(p) for p in term.split()]
    body = r"[\s\-]+".join(parts)
    if len(term) <= 2:  # short tokens: exact case, no plural
        pattern = r"(?<![A-Za-z0-9+#])" + body + r"(?![A-Za-z0-9+#])"
        return re.search(pattern, text) is not None
    pattern = r"(?<![A-Za-z0-9+#])" + body + r"(?:s|es)?(?![A-Za-z0-9+#])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def verify_skill(skill: str, description: str) -> bool:
    """CRITICAL RULE: skill (or a listed synonym) must appear in the original description."""
    terms = SYNONYMS.get(skill, []) + [skill]
    return any(_term_in_text(t, description) for t in terms)


def clean_and_verify(raw_skills, description):
    """Normalise, de-duplicate, and drop unverified skills. Returns (kept, dropped)."""
    kept, dropped, seen = [], [], set()
    for raw in raw_skills:
        skill = normalise(raw)
        if not skill or skill.lower() in seen:
            continue
        seen.add(skill.lower())
        (kept if verify_skill(skill, description) else dropped).append(skill)
    return kept, dropped


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")


def parse_skill_json(text: str):
    """Parse the model output into a list of strings, or raise ExtractionError."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
        if not m:
            raise ExtractionError("Model did not return JSON.")
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise ExtractionError(f"Invalid JSON from model: {e}")
    if isinstance(data, dict):
        data = data.get("skills")
    if not isinstance(data, list) or not all(isinstance(s, str) for s in data):
        raise ExtractionError("JSON must be a list of skill strings.")
    return data


def _chat(client, model, prompt, max_tokens, json_mode):
    kwargs = dict(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=max_tokens,
    )
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content
        except Exception as e:  # groq.RateLimitError, APIConnectionError, ...
            name = type(e).__name__
            if attempt < 2 and name in ("RateLimitError", "APIConnectionError", "APITimeoutError"):
                time.sleep(2 * (attempt + 1))
                continue
            raise ExtractionError(f"Groq API error ({name}): {e}")


def extract_skills(client, description, model=DEFAULT_MODEL, prompt_name="extract_skills_v1"):
    """Call Groq for ONE description and return (kept, dropped, n_raw)."""
    description = (description or "").strip()
    if not description:
        return [], [], 0
    prompt = load_prompt(prompt_name).replace("{description}", description)
    raw = parse_skill_json(_chat(client, model, prompt, 500, True))
    kept, dropped = clean_and_verify(raw, description)
    return kept, dropped, len(raw)


def write_summary(client, role, table_text, n_postings, model=DEFAULT_MODEL):
    prompt = (load_prompt("summary")
              .replace("{role}", role)
              .replace("{n_postings}", str(n_postings))
              .replace("{table}", table_text))
    return _chat(client, model, prompt, 400, False).strip()
