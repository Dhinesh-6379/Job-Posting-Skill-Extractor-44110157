"""Generates the synthetic data/job_postings.csv (96 rows). Run: python data/generate_dataset.py"""
import csv
import random
from pathlib import Path

random.seed(11)
# role -> (technical pool, soft pool); strings are written exactly as they appear in postings
ROLES = {
    "Data Analyst": (["SQL", "Excel", "Power BI", "Tableau", "Python", "Pandas", "Statistics", "Data Visualization"],
                     ["communication skills", "problem-solving", "attention to detail", "stakeholder management"]),
    "Data Scientist": (["Python", "ML", "Machine Learning", "Deep Learning", "scikit-learn", "TensorFlow", "SQL", "Statistics", "NLP"],
                       ["communication skills", "critical thinking", "teamwork", "problem solving"]),
    "Frontend Developer": (["JS", "JavaScript", "TypeScript", "React", "HTML", "CSS", "Redux", "Git", "REST APIs"],
                           ["teamwork", "communication skills", "attention to detail", "time management"]),
    "Backend Developer": (["Java", "Spring Boot", "Python", "Django", "Postgres", "PostgreSQL", "Docker", "REST APIs", "Microservices"],
                          ["problem solving", "teamwork", "communication skills", "leadership"]),
    "Full Stack Developer": (["JavaScript", "React", "Node.js", "MongoDB", "SQL", "Git", "Docker", "REST APIs", "TypeScript"],
                             ["teamwork", "time management", "problem-solving", "communication skills"]),
    "DevOps Engineer": (["Docker", "Kubernetes", "K8s", "AWS", "Terraform", "Jenkins", "Linux", "CI/CD", "Git", "Python"],
                        ["problem solving", "teamwork", "communication skills", "time management"]),
    "Machine Learning Engineer": (["Python", "ML", "PyTorch", "TensorFlow", "Docker", "AWS", "MLOps", "SQL", "Large Language Models", "Git"],
                                  ["problem solving", "communication skills", "teamwork", "critical thinking"]),
    "Business Analyst": (["SQL", "Excel", "JIRA", "Requirements Gathering", "Power BI", "Agile", "Statistics"],
                         ["stakeholder management", "communication skills", "problem solving", "leadership"]),
}
COMPANIES = ["Nimbus Labs", "Orchid Systems", "BlueKite Tech", "Vertex Analytics", "Lumen Works", "Cobalt Digital",
             "Zenith Soft", "Aurora Data", "PixelForge", "Meridian IT", "Quantum Leaf", "Saffron Software"]
CITIES = ["Chennai", "Bengaluru", "Hyderabad", "Pune", "Mumbai", "Gurugram"]
EXP = ["0-1 years", "1-3 years", "2-4 years", "3-5 years", "5-8 years"]


def listing(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def describe(role, city, tech, soft, style):
    if style == "short":
        return f"{role} needed. Must know {tech[0]} and {tech[1]}."
    if style == "bullet":
        lines = [f"{role} - {city}", "Requirements:"] + [f"• {t}" for t in tech] + ["Good to have:"] + [f"• {s}" for s in soft]
        return "\n".join(lines)
    return (f"We are looking for a {role} to join our team in {city}. You will work with {listing(tech[:3])} every day. "
            f"The ideal candidate has hands-on experience in {listing(tech[3:])} and demonstrates {listing(soft)}. "
            f"You will collaborate with product and engineering teams to ship reliable work.")


rows = []
for i in range(96):
    role = list(ROLES)[i % len(ROLES)]
    tech_pool, soft_pool = ROLES[role]
    style = random.choices(["prose", "bullet", "short"], [0.6, 0.3, 0.1])[0]
    tech = random.sample(tech_pool, random.randint(5, 7) if style != "short" else 2)
    soft = random.sample(soft_pool, 2)
    city = random.choice(CITIES)
    rows.append([f"J{i + 1:03d}", random.choice(COMPANIES), role, city, random.choice(EXP),
                 describe(role, city, tech, soft, style)])

out = Path(__file__).parent / "job_postings.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["job_id", "company", "role", "location", "experience", "description"])
    w.writerows(rows)
print(f"Wrote {len(rows)} rows to {out}")
