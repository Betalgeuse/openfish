"""
NERExtractor — Named Entity Recognition and Relation Extraction.
Uses a single LLM call per text chunk (vs graphiti's 10+ calls).
"""

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger('mirofish.ner')


class NERExtractor:
    """Extract entities and relations from text using a local LLM."""

    def __init__(self, llm_client=None, max_retries: int = 3):
        if llm_client is None:
            from ..utils.llm_client import LLMClient
            llm_client = LLMClient()
        self.llm = llm_client
        self.max_retries = max_retries

    def extract(self, text: str, ontology: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract entities and relations from text based on the provided ontology.

        Returns:
            {"entities": [...], "relations": [...]}
        """
        ontology_text = self._format_ontology(ontology)

        system_msg = (
            "You are a named entity recognition and relation extraction expert. "
            "Extract entities and relations from the given text based on the provided ontology. "
            "Return ONLY a valid JSON object with exactly two keys: \"entities\" and \"relations\". "
            "No explanation, no markdown, just JSON."
        )

        user_msg = (
            f"ONTOLOGY (use as guide, not strict filter):\n{ontology_text}\n\n"
            f"TEXT:\n{text}\n\n"
            "Extract ALL named entities from the text above. Include: company names, organization names, person names, "
            "product names, regulatory bodies, financial instruments, legislation names, geographic locations mentioned as actors.\n"
            "Use the ontology types as a guide - if something fits a type, use it. If not, use 'Organization' or 'Person' as fallback.\n"
            "Do NOT skip entities just because their type is unclear. Err on the side of including more entities.\n\n"
            "Return JSON in this exact format:\n"
            "{\"entities\": [{\"name\": \"...\", \"type\": \"...\", \"attributes\": {}}], "
            "\"relations\": [{\"source\": \"...\", \"target\": \"...\", \"type\": \"...\", \"fact\": \"...\"}]}"
        )

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        for attempt in range(self.max_retries):
            try:
                result = self.llm.chat_json(messages, temperature=0.1, max_tokens=4096)
                return self._validate_and_clean(result, ontology)
            except Exception as e:
                logger.warning(f"NER attempt {attempt + 1}/{self.max_retries} failed: {e}")

        logger.error("NER extraction failed after all retries, returning empty result")
        return {"entities": [], "relations": []}

    def _format_ontology(self, ontology: Dict[str, Any]) -> str:
        lines: List[str] = []

        entity_types = ontology.get("entity_types", [])
        if entity_types:
            lines.append("ENTITY TYPES:")
            for et in entity_types:
                if isinstance(et, dict):
                    name = et.get("name", "")
                    desc = et.get("description", "")
                    attrs = [
                        (a["name"] if isinstance(a, dict) else a)
                        for a in et.get("attributes", [])
                    ]
                else:
                    name, desc, attrs = str(et), "", []
                line = f"  - {name}"
                if desc:
                    line += f": {desc}"
                if attrs:
                    line += f" (attributes: {', '.join(attrs)})"
                lines.append(line)

        edge_types = ontology.get("edge_types", [])
        if edge_types:
            lines.append("RELATION TYPES:")
            for rt in edge_types:
                if isinstance(rt, dict):
                    name = rt.get("name", "")
                    desc = rt.get("description", "")
                else:
                    name, desc = str(rt), ""
                line = f"  - {name}"
                if desc:
                    line += f": {desc}"
                lines.append(line)

        return "\n".join(lines) if lines else "No specific ontology provided. Extract general entities and relations."

    def _validate_and_clean(self, result: Dict, ontology: Dict[str, Any]) -> Dict[str, Any]:
        entities = result.get("entities", [])
        relations = result.get("relations", [])

        if not isinstance(entities, list):
            entities = []
        if not isinstance(relations, list):
            relations = []

        # Collect valid entity type names from ontology
        valid_types = {
            (et["name"] if isinstance(et, dict) else str(et)).lower()
            for et in ontology.get("entity_types", [])
        }

        # Deduplicate entities by normalized name
        seen: Dict[str, str] = {}  # lower_name -> original_name
        clean_entities: List[Dict] = []

        for ent in entities:
            if not isinstance(ent, dict):
                continue
            name = str(ent.get("name", "")).strip()
            if not name:
                continue
            norm = name.lower()
            if norm in seen:
                continue
            seen[norm] = name
            ent_type = str(ent.get("type", "Entity")).strip()
            # Accept type even if not in ontology (lenient)
            attrs = ent.get("attributes", {})
            if not isinstance(attrs, dict):
                attrs = {}
            clean_entities.append({"name": name, "type": ent_type, "attributes": attrs})

        # Validate relations; auto-create missing entities
        clean_relations: List[Dict] = []
        for rel in relations:
            if not isinstance(rel, dict):
                continue
            src = str(rel.get("source", "")).strip()
            tgt = str(rel.get("target", "")).strip()
            if not src or not tgt:
                continue
            # Auto-create placeholder entities for orphaned relations
            for node_name in (src, tgt):
                if node_name.lower() not in seen:
                    seen[node_name.lower()] = node_name
                    clean_entities.append({"name": node_name, "type": "Entity", "attributes": {}})
            rel_type = str(rel.get("type", "RELATES_TO")).strip()
            fact = str(rel.get("fact", f"{src} {rel_type} {tgt}")).strip()
            clean_relations.append({"source": src, "target": tgt, "type": rel_type, "fact": fact})

        return {"entities": clean_entities, "relations": clean_relations}
