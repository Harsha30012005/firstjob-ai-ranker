"""
FirstJob AI — Intelligent Candidate Ranking System
Redrob Hackathon: India.Runs AI Challenge

Strategy: Multi-dimensional semantic scoring that reads between the lines of the JD.
The JD explicitly warns: keyword matching is a TRAP.
We score 5 dimensions: Career DNA, Semantic Fit, Availability, Red Flags, Behavioral Signals.
"""

import json
import csv
import re
import math
import argparse
from datetime import datetime, date

# ─────────────────────────────────────────────────────────────────────
# JD INTELLIGENCE — What this role REALLY needs (not just keywords)
# ─────────────────────────────────────────────────────────────────────

JD_INTELLIGENCE = {
    # Core role signal words extracted from JD meaning, not just text
    "role_titles_ideal": [
        "ml engineer", "machine learning engineer", "ai engineer", "search engineer",
        "senior engineer", "applied scientist", "data scientist", "nlp engineer",
        "ranking engineer", "retrieval engineer", "recommendation engineer",
        "backend engineer", "software engineer"
    ],

    # Skills that ACTUALLY matter for this role (with weights)
    "core_skills": {
        # Must-have production ML skills (high weight)
        "sentence transformers": 10, "embeddings": 10, "vector search": 10,
        "semantic search": 10, "faiss": 9, "pinecone": 9, "weaviate": 9,
        "qdrant": 9, "milvus": 9, "elasticsearch": 8, "opensearch": 8,
        "retrieval": 9, "ranking": 9, "recommendation": 8,
        "bm25": 8, "hybrid search": 9, "dense retrieval": 9,
        "fine-tuning": 8, "fine tuning": 8, "lora": 7, "qlora": 7, "peft": 7,
        "llm": 8, "large language model": 8, "transformer": 8,
        "nlp": 8, "information retrieval": 9, "ir": 7,
        "ndcg": 8, "mrr": 7, "map": 6, "learning to rank": 8,
        "xgboost": 6, "lightgbm": 6,
        "python": 7, "pytorch": 7, "tensorflow": 6,
        "mlops": 6, "a/b testing": 7, "evaluation": 7,
        "airflow": 5, "spark": 5, "kafka": 5,
        "bgd": 6, "e5": 6, "openai": 5,
    },

    # Red flag company types (consulting-only career = disqualifier)
    "consulting_companies": [
        "tcs", "tata consultancy", "infosys", "wipro", "accenture",
        "cognizant", "capgemini", "hcl", "tech mahindra", "hexaware",
        "mphasis", "l&t infotech", "ltimindtree"
    ],

    # Product company signals (positive)
    "product_company_signals": [
        "startup", "series a", "series b", "saas", "platform",
        "product", "founded", "seed"
    ],

    # Experience range: 5-9 years ideal
    "exp_years_ideal_min": 5,
    "exp_years_ideal_max": 9,
    "exp_years_hard_min": 3,
    "exp_years_hard_max": 15,

    # Location signals (India preferred)
    "preferred_locations": ["pune", "noida", "hyderabad", "mumbai", "delhi", "bangalore", "bengaluru", "india"],

    # Career history keywords showing REAL AI/ML work
    "production_ml_signals": [
        "deployed", "production", "shipped", "built", "scaled",
        "real-time", "pipeline", "system", "infrastructure",
        "recommendation", "ranking", "retrieval", "search",
        "embedding", "model", "training", "inference",
        "a/b test", "experiment", "evaluation", "benchmark",
        "latency", "throughput", "scale", "million", "billion"
    ],

    # Title-chasing red flag: many companies in short time
    "title_chasing_threshold_months": 18,

    # Notice period preference
    "notice_preferred_days": 30,

    # Disqualifying title patterns
    "disqualifying_titles": [
        "marketing manager", "hr manager", "accountant", "civil engineer",
        "mechanical engineer", "graphic designer", "content writer",
        "sales executive", "customer support", "operations manager",
        "project manager", "business analyst"
    ]
}


# ─────────────────────────────────────────────────────────────────────
# SCORING ENGINE
# ─────────────────────────────────────────────────────────────────────

def score_candidate(candidate: dict) -> tuple[float, str]:
    """
    Score a candidate 0-1 across 5 dimensions.
    Returns (score, reasoning_string)
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    education = candidate.get("education", [])
    signals = candidate.get("redrob_signals", {})
    certs = candidate.get("certifications", [])

    scores = {}
    notes = []

    # ── DIMENSION 1: HARD DISQUALIFIER CHECK (0 or 1 multiplier) ────
    disqualifier = check_disqualifiers(profile, career, skills)
    if disqualifier["disqualified"]:
        return 0.01, disqualifier["reason"]

    # ── DIMENSION 2: ROLE TITLE & CAREER DNA (0-30 pts) ─────────────
    title_score, title_note = score_title_and_career_dna(profile, career)
    scores["title_career"] = title_score
    notes.append(title_note)

    # ── DIMENSION 3: SKILLS — SEMANTIC NOT KEYWORD (0-30 pts) ───────
    skill_score, skill_note = score_skills_intelligently(skills, career, certs)
    scores["skills"] = skill_score
    notes.append(skill_note)

    # ── DIMENSION 4: EXPERIENCE & TRAJECTORY (0-20 pts) ─────────────
    exp_score, exp_note = score_experience_trajectory(profile, career)
    scores["experience"] = exp_score
    notes.append(exp_note)

    # ── DIMENSION 5: BEHAVIORAL AVAILABILITY SIGNALS (0-20 pts) ─────
    signal_score, signal_note = score_behavioral_signals(signals)
    scores["behavioral"] = signal_score
    notes.append(signal_note)

    # ── BONUS: Red flag penalties ────────────────────────────────────
    red_flag_penalty = check_red_flags(career, signals, profile)
    scores["red_flags"] = red_flag_penalty  # negative value

    # ── FINAL SCORE (normalise to 0-1) ──────────────────────────────
    raw = (
        scores["title_career"] +
        scores["skills"] +
        scores["experience"] +
        scores["behavioral"] +
        scores["red_flags"]
    )
    # Max possible = 30+30+20+20 = 100
    final = max(0.0, min(1.0, raw / 100.0))

    # Build reasoning string
    reasoning = f"{profile.get('current_title','?')} | {profile.get('years_of_experience',0):.1f}yrs | " + " | ".join(notes)

    return final, reasoning[:200]


def check_disqualifiers(profile, career, skills):
    """Hard disqualifiers from JD."""
    current_title = (profile.get("current_title") or "").lower()

    # Pure non-ML title with no ML career history
    bad_titles = JD_INTELLIGENCE["disqualifying_titles"]
    is_bad_title = any(bt in current_title for bt in bad_titles)

    # Check if career history has ANY ML/AI work
    career_text = " ".join([
        (r.get("title", "") + " " + r.get("description", "")).lower()
        for r in career
    ])

    ml_signals = JD_INTELLIGENCE["production_ml_signals"]
    core_skills_list = list(JD_INTELLIGENCE["core_skills"].keys())
    has_ml_work = any(s in career_text for s in core_skills_list[:20])

    if is_bad_title and not has_ml_work:
        return {"disqualified": True, "reason": f"Non-technical role ({current_title}) with no ML/AI work history"}

    # Consulting-only career
    companies = [r.get("company", "").lower() for r in career]
    consulting = JD_INTELLIGENCE["consulting_companies"]
    all_consulting = all(any(c in company for c in consulting) for company in companies) if companies else False
    if all_consulting and len(companies) >= 2:
        return {"disqualified": True, "reason": "Entire career in consulting firms only (TCS/Infosys/Wipro etc.)"}

    return {"disqualified": False, "reason": ""}


def score_title_and_career_dna(profile, career):
    """Score based on actual role fit and career trajectory."""
    score = 0
    current_title = (profile.get("current_title") or "").lower()
    current_industry = (profile.get("current_industry") or "").lower()

    # Title match
    ideal_titles = JD_INTELLIGENCE["role_titles_ideal"]
    if any(t in current_title for t in ["ml engineer", "machine learning", "ai engineer"]):
        score += 18
        note = "Strong ML/AI title"
    elif any(t in current_title for t in ["data scientist", "applied scientist", "nlp"]):
        score += 15
        note = "Relevant data/science title"
    elif any(t in current_title for t in ["backend engineer", "software engineer", "senior engineer"]):
        score += 10
        note = "Engineering title with potential"
    elif any(t in current_title for t in ["research", "researcher"]):
        score += 5
        note = "Research title (production experience needed)"
    else:
        score += 2
        note = f"Weak title match ({current_title[:30]})"

    # Career DNA: look at WHAT they actually built, not just titles
    production_count = 0
    ranking_rec_count = 0
    product_company_count = 0
    consulting_count = 0

    consulting_names = JD_INTELLIGENCE["consulting_companies"]
    prod_signals = JD_INTELLIGENCE["production_ml_signals"]

    for role in career:
        desc = (role.get("description", "") + " " + role.get("title", "")).lower()
        company = role.get("company", "").lower()

        # Count production ML work
        prod_hits = sum(1 for s in prod_signals if s in desc)
        if prod_hits >= 3:
            production_count += 1

        # Ranking/search/recommendation specifically
        if any(k in desc for k in ["ranking", "retrieval", "recommendation", "search", "embedding"]):
            ranking_rec_count += 1

        # Product vs consulting
        if any(c in company for c in consulting_names):
            consulting_count += 1
        else:
            product_company_count += 1

    # Score career DNA
    if ranking_rec_count >= 2:
        score += 8
        note += f"; {ranking_rec_count} roles with ranking/search/rec work"
    elif ranking_rec_count == 1:
        score += 4
        note += "; 1 role with ranking/retrieval work"

    if product_company_count >= 2:
        score += 4
        note += f"; {product_company_count} product company roles"

    if consulting_count > 0 and product_company_count == 0:
        score -= 3

    return min(30, score), note


def score_skills_intelligently(skills, career, certs):
    """Score skills considering endorsements, duration AND career evidence."""
    score = 0
    core_skills = JD_INTELLIGENCE["core_skills"]

    matched_skills = []
    skill_points = 0

    for skill in skills:
        name = skill.get("name", "").lower()
        proficiency = skill.get("proficiency", "beginner").lower()
        endorsements = skill.get("endorsements", 0)
        duration_months = skill.get("duration_months", 0)

        # Check if skill matches core requirements
        for core_skill, weight in core_skills.items():
            if core_skill in name or name in core_skill:
                # Trust multiplier: endorsements + duration + proficiency
                trust = 1.0
                if proficiency == "advanced":
                    trust *= 1.3
                elif proficiency == "intermediate":
                    trust *= 1.0
                else:
                    trust *= 0.6

                # Endorsements signal: capped at 50
                endorse_boost = min(endorsements / 50, 1.0) * 0.3
                trust += endorse_boost

                # Duration signal: 24+ months = real experience
                if duration_months >= 24:
                    trust *= 1.2
                elif duration_months < 6:
                    trust *= 0.7

                points = weight * trust
                skill_points += points
                matched_skills.append(name)
                break

    # Also mine career history for implicit skills not listed
    career_text = " ".join([
        (r.get("description", "") + " " + r.get("title", "")).lower()
        for r in career
    ])

    implicit_bonus = 0
    implicit_skills = []
    high_value_implicit = {
        "vector": 4, "embedding": 5, "faiss": 5, "pinecone": 5,
        "retrieval": 5, "ranking": 5, "recommendation": 4,
        "fine-tun": 4, "fine tun": 4, "transformer": 4,
        "a/b test": 4, "ndcg": 5, "mrr": 4,
        "sentence-transformer": 6, "dense": 3, "hybrid": 4
    }
    for kw, pts in high_value_implicit.items():
        if kw in career_text and kw not in " ".join(matched_skills):
            implicit_bonus += pts
            implicit_skills.append(kw)

    # Certifications bonus
    cert_bonus = 0
    for cert in certs:
        cert_name = (cert.get("name", "") + " " + cert.get("issuer", "")).lower()
        if any(k in cert_name for k in ["ml", "ai", "deep learning", "nlp", "tensorflow", "pytorch", "aws ml"]):
            cert_bonus += 2

    total_skill_score = min(skill_points / 8, 20) + min(implicit_bonus / 4, 7) + min(cert_bonus, 3)

    n_matched = len(set(matched_skills))
    note = f"{n_matched} core skills matched"
    if implicit_skills:
        note += f"; evidence of {len(implicit_skills)} implicit skills in work history"

    return min(30, total_skill_score), note


def score_experience_trajectory(profile, career):
    """Score experience years, trajectory, and company quality."""
    score = 0
    yoe = profile.get("years_of_experience", 0)

    # Experience years
    ideal_min = JD_INTELLIGENCE["exp_years_ideal_min"]
    ideal_max = JD_INTELLIGENCE["exp_years_ideal_max"]

    if ideal_min <= yoe <= ideal_max:
        score += 12
        note = f"{yoe}y exp (ideal range)"
    elif yoe < ideal_min:
        # Under 5 years: partial credit
        score += max(0, 8 - (ideal_min - yoe) * 2)
        note = f"{yoe}y exp (below ideal)"
    else:
        # Over 9 years: slight penalty for over-seniority
        score += max(4, 12 - (yoe - ideal_max))
        note = f"{yoe}y exp (above ideal)"

    # Location preference
    location = (profile.get("location", "") + " " + profile.get("country", "")).lower()
    preferred = JD_INTELLIGENCE["preferred_locations"]
    if any(loc in location for loc in preferred):
        score += 4
        note += "; preferred location"

    # Trajectory: are they growing in ML/AI direction?
    if career:
        recent = career[0]  # most recent role
        recent_title = recent.get("title", "").lower()
        recent_desc = recent.get("description", "").lower()

        if any(t in recent_title for t in ["ml", "ai", "machine learning", "data science", "nlp"]):
            score += 4
            note += "; currently in ML/AI role"
        elif any(s in recent_desc for s in ["embedding", "model", "retrieval", "ranking"]):
            score += 2
            note += "; current role has ML work"

    return min(20, score), note


def score_behavioral_signals(signals):
    """Score candidate availability and engagement from Redrob signals."""
    score = 0

    # Response rate is critical (JD explicitly mentions this)
    response_rate = signals.get("recruiter_response_rate", 0)
    if response_rate >= 0.7:
        score += 8
    elif response_rate >= 0.4:
        score += 5
    elif response_rate >= 0.2:
        score += 2
    else:
        score += 0

    # Recency: last active date
    last_active = signals.get("last_active_date")
    if last_active:
        try:
            la = datetime.strptime(last_active, "%Y-%m-%d").date()
            days_inactive = (date.today() - la).days
            if days_inactive <= 30:
                score += 5
            elif days_inactive <= 90:
                score += 3
            elif days_inactive <= 180:
                score += 1
        except:
            pass

    # Open to work flag
    if signals.get("open_to_work_flag"):
        score += 2

    # Notice period
    notice = signals.get("notice_period_days", 90)
    if notice <= 30:
        score += 3
    elif notice <= 60:
        score += 1

    # Profile completeness
    completeness = signals.get("profile_completeness_score", 0)
    if completeness >= 0.8:
        score += 1

    # GitHub activity (relevant for this role)
    github_score = signals.get("github_activity_score", 0)
    if github_score >= 0.7:
        score += 1

    note = f"response_rate={response_rate:.0%}"
    if signals.get("open_to_work_flag"):
        note += "; open to work"

    return min(20, score), note


def check_red_flags(career, signals, profile):
    """Detect red flags and return penalty points (negative)."""
    penalty = 0

    # Title-chasing: multiple short stints
    short_stints = sum(
        1 for r in career
        if r.get("duration_months", 99) < JD_INTELLIGENCE["title_chasing_threshold_months"]
        and not r.get("is_current", False)
    )
    if short_stints >= 3:
        penalty -= 8

    # Very low response rate
    rr = signals.get("recruiter_response_rate", 0.5)
    if rr < 0.1:
        penalty -= 5

    # Not active recently (6+ months)
    last_active = signals.get("last_active_date")
    if last_active:
        try:
            la = datetime.strptime(last_active, "%Y-%m-%d").date()
            if (date.today() - la).days > 180:
                penalty -= 3
        except:
            pass

    return penalty


# ─────────────────────────────────────────────────────────────────────
# MAIN RUNNER
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="FirstJob AI — Intelligent Candidate Ranker")
    parser.add_argument("--candidates", default="candidates.jsonl", help="Path to candidates.jsonl")
    parser.add_argument("--out", default="submission.csv", help="Output CSV path")
    parser.add_argument("--top", type=int, default=100, help="Number of candidates to output")
    args = parser.parse_args()

    print(f"Loading candidates from {args.candidates}...")
    results = []

    with open(args.candidates, "r") as f:
        for i, line in enumerate(f):
            if i % 10000 == 0 and i > 0:
                print(f"  Processed {i} candidates...")
            try:
                candidate = json.loads(line.strip())
                score, reasoning = score_candidate(candidate)
                results.append({
                    "candidate_id": candidate["candidate_id"],
                    "score": score,
                    "reasoning": reasoning
                })
            except Exception as e:
                continue

    print(f"Scoring complete. Sorting {len(results)} candidates...")

    # Sort by score descending
    results.sort(key=lambda x: x["score"], reverse=True)

    # Write top N
    top_n = results[:args.top]
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        for rank, r in enumerate(top_n, 1):
            writer.writerow({
                "candidate_id": r["candidate_id"],
                "rank": rank,
                "score": round(r["score"], 4),
                "reasoning": r["reasoning"]
            })

    print(f"\nDone! Top {args.top} candidates written to {args.out}")
    print("\nTop 10 Preview:")
    for r in top_n[:10]:
        print(f"  #{top_n.index(r)+1} {r['candidate_id']} | score={r['score']:.4f} | {r['reasoning'][:80]}")


if __name__ == "__main__":
    main()
