"""
skill_section_agent.py - Extracts skill phrases from each resume.
Owner: Member 4 (Faisal Barkat Khorasi)

Strategy:
    1. Locate a "skills" section header via a permissive regex
    2. Capture content until the next section header (or end of resume)
    3. Tokenize on commas / pipes / bullets / newlines
    4. Lowercase, strip, deduplicate, drop near-empty fragments
    5. Fall back to a vocabulary-based scan if no section found
"""

import re
import pandas as pd


_SKILL_HEADER_RE = re.compile(
    r"(technical\s+skills?|skill\s+set|skills?\s*[:\-]|core\s+competencies|"
    r"areas?\s+of\s+expertise|expertise|proficiencies|key\s+skills?)",
    re.IGNORECASE,
)

_SECTION_HEADER_RE = re.compile(
    r"(?im)^\s*(experience|work\s+experience|education|projects?|"
    r"certifications?|awards?|publications?|references?|summary|"
    r"objective|interests?|accomplishments?|professional\s+experience|"
    r"employment|career\s+history|languages|hobbies)\s*[:\-]?\s*$"
)

_DELIMITERS = re.compile(r"[,\|•‣◦⁃\*\n\r;]+")
_WORDLIKE = re.compile(r"[a-z][a-z0-9 +#.\-/]+")

# Vocabulary fallback - common technical/professional skills.
# Used only when section detection fails.
_FALLBACK_VOCAB = {
    "python", "java", "javascript", "c++", "c#", "sql", "html", "css",
    "react", "angular", "node.js", "django", "flask", "spring",
    "machine learning", "deep learning", "data analysis", "data mining",
    "tableau", "power bi", "excel", "r", "matlab", "sas", "spss",
    "aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "git",
    "linux", "unix", "windows", "tcp/ip", "networking",
    "leadership", "communication", "teamwork", "problem solving",
    "project management", "agile", "scrum", "six sigma",
    "accounting", "auditing", "financial analysis", "budgeting",
    "tax", "payroll", "quickbooks", "sap",
    "recruiting", "onboarding", "training", "compliance",
    "patient care", "clinical", "nursing", "phlebotomy",
    "marketing", "seo", "social media", "content creation",
    "autocad", "solidworks", "matlab", "simulink",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy",
}


class SkillSectionAgent:
    def __init__(self, config):
        self.config = config

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["skills"] = df["clean_text"].apply(self.extract_skills)
        df["skill_count"] = df["skills"].apply(len)
        df["skill_source"] = df.apply(
            lambda r: "section" if r["skill_count"] > 0
            and self._has_section_header(r["clean_text"]) else
            ("vocab" if r["skill_count"] > 0 else "none"),
            axis=1,
        )
        return df

    @staticmethod
    def _has_section_header(text: str) -> bool:
        return bool(_SKILL_HEADER_RE.search(text))

    def extract_skills(self, text: str) -> list:
        if not isinstance(text, str) or not text.strip():
            return []
        section = self._extract_section(text)
        if section:
            tokens = self._tokenize(section)
            if tokens:
                return tokens
        return self._vocab_fallback(text)

    def _extract_section(self, text: str) -> str:
        match = _SKILL_HEADER_RE.search(text)
        if not match:
            return ""
        start = match.end()
        sub = text[start:]
        next_section = _SECTION_HEADER_RE.search(sub)
        if next_section:
            sub = sub[: next_section.start()]
        # Cap at 1500 chars to avoid runaway sections
        return sub[:1500]

    def _tokenize(self, section: str) -> list:
        raw = _DELIMITERS.split(section)
        seen = []
        out = []
        for tok in raw:
            tok = tok.strip(" \t:.-").lower()
            if not tok or len(tok) < 2 or len(tok) > 60:
                continue
            if not _WORDLIKE.match(tok):
                continue
            # Filter long sentences masquerading as skills
            if len(tok.split()) > 6:
                continue
            if tok in seen:
                continue
            seen.append(tok)
            out.append(tok)
        return out

    def _vocab_fallback(self, text: str) -> list:
        found = []
        for skill in _FALLBACK_VOCAB:
            # word-boundary-aware substring search
            pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
            if re.search(pattern, text):
                found.append(skill)
        return found
