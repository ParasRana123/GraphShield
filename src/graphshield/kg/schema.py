"""Neo4j Knowledge Graph schema constraints, indexes, and Cypher query loader."""

from __future__ import annotations

from pathlib import Path

QUERIES_PATH = Path(__file__).with_name("queries.cypher")

SCHEMA_CONSTRAINTS = [
    "CREATE CONSTRAINT account_id_unique IF NOT EXISTS FOR (a:Account) REQUIRE a.account_id IS UNIQUE",
    "CREATE CONSTRAINT device_id_unique IF NOT EXISTS FOR (d:Device) REQUIRE d.device_id IS UNIQUE",
    "CREATE CONSTRAINT ip_id_unique IF NOT EXISTS FOR (i:IP) REQUIRE i.ip_id IS UNIQUE",
    "CREATE CONSTRAINT merchant_id_unique IF NOT EXISTS FOR (m:Merchant) REQUIRE m.merchant_id IS UNIQUE",
    "CREATE CONSTRAINT tx_id_unique IF NOT EXISTS FOR (t:Transaction) REQUIRE t.tx_id IS UNIQUE",
    "CREATE INDEX account_risk_idx IF NOT EXISTS FOR (a:Account) ON (a.risk_score)",
    "CREATE INDEX tx_step_idx IF NOT EXISTS FOR (t:Transaction) ON (t.time_step)",
    "CREATE INDEX tx_amount_idx IF NOT EXISTS FOR (t:Transaction) ON (t.amount)",
]


def load_cypher_queries(path: str | Path | None = None) -> dict[str, str]:
    """Parse named Cypher queries delimited by ``// name: <query_name>`` markers."""
    qpath = Path(path) if path is not None else QUERIES_PATH
    text = qpath.read_text(encoding="utf-8")
    queries: dict[str, str] = {}
    current_name: str | None = None
    buf: list[str] = []

    for line in text.splitlines():
        if line.strip().lower().startswith("// name:"):
            if current_name and buf:
                queries[current_name] = "\n".join(buf).strip()
            current_name = line.split(":", 1)[1].strip()
            buf = []
        else:
            if current_name is not None:
                buf.append(line)

    if current_name and buf:
        queries[current_name] = "\n".join(buf).strip()
    return queries
