// Curated fraud-hunting Cypher library for GraphShield Neo4j Knowledge Graph

// name: khop_subgraph
MATCH path = (center:Account {account_id: $account_id})-[:SENT|RECEIVED|USES_DEVICE|USES_IP|PAID_TO*1..2]-(neighbor)
WITH nodes(path) AS ns, relationships(path) AS rs
LIMIT $limit
RETURN ns, rs;

// name: circular_laundering_cycles
MATCH p = (a:Account {account_id: $account_id})-[:SENT]->(:Transaction)-[:RECEIVED]->(b:Account)
  -[:SENT]->(:Transaction)-[:RECEIVED]->(c:Account)
  -[:SENT]->(:Transaction)-[:RECEIVED]->(a)
RETURN [n IN nodes(p) WHERE n:Account | n.account_id] AS cycle_accounts,
       [n IN nodes(p) WHERE n:Transaction | {tx_id: n.tx_id, amount: n.amount, step: n.time_step}] AS transactions
LIMIT 15;

// name: smurfing_fan_out
MATCH (origin:Account {account_id: $account_id})-[:SENT]->(t1:Transaction)-[:RECEIVED]->(mule:Account)
  -[:SENT]->(t2:Transaction)-[:RECEIVED]->(collector:Account)
WHERE origin <> collector AND mule <> origin AND mule <> collector
  AND t1.amount >= 7800 AND t1.amount < 10000
  AND abs(t2.time_step - t1.time_step) <= 2
RETURN origin.account_id AS origin,
       collector.account_id AS collector,
       collect(DISTINCT mule.account_id) AS mules,
       count(DISTINCT t1) AS fan_out_count,
       round(sum(t1.amount), 2) AS total_structured_amount
ORDER BY fan_out_count DESC
LIMIT 10;

// name: shared_device_clusters
MATCH (a:Account {account_id: $account_id})-[:USES_DEVICE]->(d:Device)<-[:USES_DEVICE]-(peer:Account)
WHERE a <> peer
RETURN d.device_id AS device_id,
       d.is_emulator AS is_emulator,
       collect(DISTINCT peer.account_id) AS linked_accounts,
       count(DISTINCT peer) AS shared_count
ORDER BY shared_count DESC
LIMIT 10;

// name: shared_ip_clusters
MATCH (a:Account {account_id: $account_id})-[:USES_IP]->(ip:IP)<-[:USES_IP]-(peer:Account)
WHERE a <> peer
RETURN ip.ip_id AS ip_id,
       ip.is_vpn_proxy AS is_vpn_proxy,
       collect(DISTINCT peer.account_id) AS linked_accounts,
       count(DISTINCT peer) AS shared_count
ORDER BY shared_count DESC
LIMIT 10;

// name: high_risk_counterparties
MATCH (a:Account {account_id: $account_id})-[:SENT|RECEIVED]-(t:Transaction)-[:SENT|RECEIVED]-(other:Account)
WHERE a <> other AND coalesce(other.risk_score, 0.0) >= $min_risk
RETURN other.account_id AS counterparty,
       other.risk_score AS risk_score,
       count(DISTINCT t) AS tx_count,
       round(sum(t.amount), 2) AS total_volume
ORDER BY risk_score DESC, total_volume DESC
LIMIT 15;
