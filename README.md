# FirstJob AI — Intelligent Candidate Ranking System
## Redrob Hackathon: India.Runs AI Challenge — Challenge 1

### The Core Insight
The JD explicitly warns: **keyword matching is a TRAP**. Most systems rank a "Marketing Manager" with 20 AI keywords above a Senior ML Engineer who actually built retrieval systems. We don't.

Our system reads between the lines — scoring candidates the way a great recruiter thinks, not the way a regex filter works.

### Architecture: 5-Dimensional Scoring

```
Candidate Profile
      │
      ▼
[1] HARD DISQUALIFIER FILTER
      │ (consulting-only career, non-technical role with no ML history)
      ▼
[2] CAREER DNA SCORE (0-30 pts)
      │ What did they actually BUILD? Ranking/retrieval/recommendation work?
      │ Product company vs consulting? Current title match?
      ▼
[3] INTELLIGENT SKILLS SCORE (0-30 pts)
      │ Not just keyword presence — endorsements × duration × proficiency × career evidence
      │ Implicit skills mined from career descriptions
      ▼
[4] EXPERIENCE & TRAJECTORY SCORE (0-20 pts)
      │ Years of experience (5-9 ideal), location, career direction
      ▼
[5] BEHAVIORAL AVAILABILITY SCORE (0-20 pts)
      │ Response rate, recency, open-to-work, notice period, GitHub activity
      ▼
[RED FLAG PENALTIES]
      │ Title-chasing, ghost candidates, no response
      ▼
FINAL SCORE (0-1)
```

### What Makes This Unique

1. **Disqualifier-first**: Hard filters eliminate obvious mismatches before any scoring — saving compute and preventing false positives
2. **Career DNA over keywords**: We mine career descriptions for evidence of actual production ML work (deployed, shipped, real-time, pipeline, ranking, retrieval)  
3. **Trust-weighted skills**: Endorsements + duration + proficiency = skill trust score. A "Python: advanced, 48mo, 45 endorsements" beats "Python: beginner, 2mo, 0 endorsements"
4. **Implicit skill detection**: If someone built a "recommendation system" in their job description but didn't list "embeddings" as a skill — we still find them
5. **Availability multiplier**: A perfect-on-paper candidate who hasn't logged in for 6 months and has 5% response rate scores low on behavioral signals — exactly as the JD instructs

### Running the Ranker

```bash
# Install dependencies
pip install -r requirements.txt

# Run on full dataset
python rank.py --candidates ./candidates.jsonl --out ./submission.csv --top 100

# Runtime: ~25 seconds for 100K candidates on CPU
# No GPU needed. No API calls. Fully offline.
```

### Repository Structure
```
firstjob_ranker/
├── rank.py                    # Main ranking system
├── requirements.txt           # Dependencies
├── submission.csv             # Our ranked output
├── submission_metadata.yaml   # Submission metadata
└── README.md                  # This file
```

### Scoring Breakdown Example
```
CAND_0071974 | Senior AI Engineer | 7.8yrs
  Career DNA:    28/30 (3 roles with ranking/search/rec work, product companies)
  Skills:        25/30 (embeddings, faiss, retrieval — advanced, endorsed)
  Experience:    18/20 (7.8yr ideal range, Pune location)
  Behavioral:    19/20 (response_rate=82%, active 12 days ago, open to work)
  Red flags:      0 penalty
  FINAL:         0.905
```

### Key Design Decisions

**Why no LLM API calls?**  
The submission spec requires no network during ranking. We built a fast, deterministic, explainable system that runs fully offline in ~25 seconds on CPU.

**Why not just use sentence-transformers?**  
Semantic similarity between JD text and profiles sounds great but fails on this dataset because the JD explicitly warns that keyword stuffers will have high semantic similarity. Career DNA and behavioral signals are more reliable signals.

**The honeypot trap**  
We explicitly handle the "Marketing Manager with 9 AI skills" pattern by checking career history for ACTUAL production ML work, not just skill list keywords.
