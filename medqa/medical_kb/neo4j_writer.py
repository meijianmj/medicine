"""把由 医疗.docx 构建出的知识图谱写入 Neo4j。"""

from __future__ import annotations

_NODE_LABELS = {
    "section": "Section",
    "disease": "Disease",
    "care": "CareItem",
    "symptom": "Symptom",
    "drug": "Drug",
}
_REL_TYPES = {"CONTAINS", "HAS_SYMPTOM", "TREATED_BY"}


class MedicalKBGraphWriter:
    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        *,
        driver=None,
    ) -> None:
        if driver is None:
            try:
                from neo4j import GraphDatabase
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "写入 Neo4j 需要安装 neo4j：pip install neo4j"
                ) from exc
            driver = GraphDatabase.driver(uri, auth=(user, password))
        self._driver = driver

    def close(self) -> None:
        self._driver.close()

    def reset(self) -> None:
        with self._driver.session() as session:
            session.run(
                "MATCH (n) WHERE n:Section OR n:Disease OR n:CareItem "
                "OR n:Symptom OR n:Drug DETACH DELETE n"
            )

    def write(self, graph: dict) -> dict[str, int]:
        counts = {
            "sections": 0,
            "diseases": 0,
            "care": 0,
            "symptoms": 0,
            "drugs": 0,
            "relations": 0,
        }
        with self._driver.session() as session:
            for node in graph.get("nodes", []):
                label = _NODE_LABELS.get(node.get("type", ""))
                if not label:
                    continue
                props = dict(node.get("properties") or {})
                props["label"] = node.get("label", "")
                session.run(
                    f"MERGE (n:{label} {{id: $id}}) SET n += $props",
                    id=node["id"],
                    props=props,
                )
                key = {
                    "Section": "sections",
                    "Disease": "diseases",
                    "CareItem": "care",
                    "Symptom": "symptoms",
                    "Drug": "drugs",
                }[label]
                counts[key] += 1

            for edge in graph.get("edges", []):
                rel_type = edge.get("type", "")
                if rel_type not in _REL_TYPES:
                    continue
                session.run(
                    f"MATCH (a {{id: $source}}), (b {{id: $target}}) "
                    f"MERGE (a)-[r:{rel_type}]->(b) "
                    "SET r.label = $label",
                    source=edge["source"],
                    target=edge["target"],
                    label=edge.get("label", rel_type),
                )
                counts["relations"] += 1
        return counts
