from typing import List, Dict, Optional
from dataclasses import dataclass
from datetime import datetime
import os
import json
import re

from transformers import pipeline
from dotenv import load_dotenv

from climate_policy_extractor.models import get_db_session, DocChunk, PolicyExtraction

load_dotenv()

@dataclass
class ExtractedPolicy:
    target_type: str
    target_value: float
    target_unit: str
    target_year: int
    conditions: Optional[List[str]] = None
    scope: Optional[str] = None
    sectors: Optional[List[str]] = None
    confidence: float = 0.0
    paragraph_id: Optional[str] = None

class PolicyExtractor:
    LABEL_MAP = {
        "LABEL_0": "emissions_reduction",
        "LABEL_1": "renewable_energy",
        "LABEL_2": "energy_efficiency",
        "LABEL_3": "other"
    }

    def __init__(self, database_url=None):
        self.extractor = pipeline(
            "text-classification",
            model="climatebert/distilroberta-base-climate-f",
            top_k=None
        )

        if database_url:
            self.session = get_db_session(database_url)
        else:
            self.session = get_db_session(os.getenv("DATABASE_URL"))

        self.prompts = {
            'target_identification': """
            Identify climate policy targets in the following text. Look for:
            1. Numerical targets (e.g., percentage reductions)
            2. Target years
            3. Scope and conditions
            Text: {text}
            """,
            'policy_classification': """
            Classify the type of climate policy:
            - Emissions reduction
            - Renewable energy
            - Energy efficiency
            - Other (specify)
            Text: {text}
            """,
            'condition_extraction': """
            Extract any conditions or dependencies for the policy target:
            - Economic conditions
            - International support
            - Technical feasibility
            Text: {text}
            """
        }

    def extract_policies(self, text: str, paragraph_id: Optional[str] = None) -> List[ExtractedPolicy]:
        max_length = 2000
        if len(text) > max_length:
            text = text[:max_length] + "..."

        policies = []
        targets = self._extract_targets(text)
        classifications = self._classify_policies(text)
        conditions = self._extract_conditions(text)

        for target in targets:
            policy = ExtractedPolicy(
                target_type=self._get_highest_score(classifications),
                target_value=target['value'],
                target_unit=target['unit'],
                target_year=target['year'],
                conditions=conditions,
                confidence=target['confidence'],
                paragraph_id=paragraph_id
            )
            policies.append(policy)
        return policies

    def _extract_targets(self, text: str) -> List[Dict]:
        try:
            prompt = self.prompts['target_identification'].format(text=text[:1500])
            results = self.extractor(prompt)
            targets = []
            for result in results[0]:
                if result['score'] > 0.5:
                    target = self._parse_target(result['label'])
                    target['confidence'] = result['score']
                    targets.append(target)
            return targets
        except Exception as e:
            print(f"⚠️ Error in _extract_targets: {str(e)}")
            return []

    def _classify_policies(self, text: str) -> List[Dict]:
        try:
            prompt = self.prompts['policy_classification'].format(text=text[:1500])
            return self.extractor(prompt)
        except Exception as e:
            print(f"⚠️ Error in _classify_policies: {str(e)}")
            return [{'label': 'unknown', 'score': 0.0}]

    def _extract_conditions(self, text: str) -> List[str]:
        try:
            prompt = self.prompts['condition_extraction'].format(text=text[:1500])
            results = self.extractor(prompt)
            return [res['label'] for res in results[0] if res['score'] > 0.3]
        except Exception as e:
            print(f"⚠️ Error in _extract_conditions: {str(e)}")
            return []

    def _parse_target(self, target_text: str) -> Dict:
        text = target_text.lower()
        value = 0.0
        unit = "unknown"
        year = 2030

        value_match = re.search(r'(\d+(?:\.\d+)?)\s*(%|percent)?', text)
        if value_match:
            value = float(value_match.group(1))
            if value_match.group(2):
                unit = "%" if "percent" in value_match.group(2) or "%" in value_match.group(2) else "unknown"

        year_match = re.search(r'\b(20[2-5][0-9])\b', text)
        if year_match:
            year = int(year_match.group(1))

        return {"value": value, "unit": unit, "year": year}

    def _get_highest_score(self, classifications: List[Dict]) -> str:
        try:
            if not classifications or not classifications[0]:
                return "unknown"
            top_label = max(classifications[0], key=lambda x: x.get('score', 0))['label']
            return self.LABEL_MAP.get(top_label, top_label)
        except Exception as e:
            print(f"⚠️ Error in _get_highest_score: {str(e)}")
            return "unknown"

    def save_extractions(self, doc_id: str, policies: List[ExtractedPolicy], chunk_id: Optional[str] = None, metadata: Optional[Dict] = None):
        paragraph_id = f"{metadata.get('source_file', 'unknown')}_p{metadata.get('paragraph_number', 'unknown')}" if metadata else None

        for policy in policies:
            extraction = PolicyExtraction(
                doc_id=doc_id,
                chunk_id=chunk_id,
                target_type=policy.target_type,
                target_value=policy.target_value,
                target_unit=policy.target_unit,
                target_year=policy.target_year,
                conditions=[str(c) for c in (policy.conditions or [])],
                scope=policy.scope,
                sectors=[str(s) for s in (policy.sectors or [])],
                confidence=policy.confidence,
                page_number=metadata.get("page_number") if metadata else None,
                paragraph_number=metadata.get("paragraph_number") if metadata else None,
                source_file=metadata.get("source_file") if metadata else None,
                paragraph_id=policy.paragraph_id or paragraph_id
            )
            self.session.add(extraction)

        self.session.commit()

    def __del__(self):
        if hasattr(self, "session") and self.session:
            self.session.close()
