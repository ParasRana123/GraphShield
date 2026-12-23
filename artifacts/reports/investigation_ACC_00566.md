# GraphShield Fraud Investigation Report: `ACC_00566`

- **Analyst Query:** Investigate suspicious structuring, laundering cycles, and shared device/IP activity for ACC_00566.
- **Composite Risk Score:** **99.6 / 100** (`CRITICAL`)
- **Model Probabilities:** GNN=`1.000` | GBDT=`0.998` | Ensemble=`0.999`
- **Account Profile:** Type=`BUSINESS`, KYC Tier=`1`, Age=`93d`, Country=`UK`

## Executive Assessment
`ACC_00566` is flagged at **CRITICAL** risk driven by 5 structural graph motif(s): **HIGH_RISK_COUNTERPARTIES, CIRCULAR_LAUNDERING_CYCLE, STRUCTURING_SMURFING**. Immediate review of cited counterparties and transactions is recommended.

## Detected Fraud Motifs
- **[HIGH] HIGH_RISK_COUNTERPARTIES** (score=0.99): Connected within 2 hops to 7 elevated-risk account(s) (top risk score: 0.99). *Citations:* `ACC_01522`, `ACC_01716`, `ACC_00356`, `ACC_02731`, `ACC_00335`, `ACC_00119`
- **[CRITICAL] CIRCULAR_LAUNDERING_CYCLE** (score=0.85): Detected 2 directed cycle(s) returning funds to ACC_00566 (e.g., ACC_01522 -> ACC_00356 -> ACC_00566 -> ACC_01716 -> ACC_01522). *Citations:* `ACC_00356`, `ACC_00566`, `ACC_01522`, `ACC_01716`
- **[HIGH] STRUCTURING_SMURFING** (score=0.69): Observed 2 transactions structured just below the $10,000 reporting threshold totaling $17,237.48. *Citations:* `TX_016181`, `TX_016182`
- **[MEDIUM] RAPID_LAYERING_PASS_THROUGH** (score=0.52): Identified 1 rapid pass-through pair(s) forwarding 75%-105% of inbound funds within 1 time step. *Citations:* `TX_016181`, `TX_016182`
- **[MEDIUM] SHARED_DEVICE_CLUSTER** (score=0.50): Device DEV_00566 (iOS) is shared with 2 other account(s). *Citations:* `DEV_00566`, `ACC_01766`, `ACC_02966`

## Grounded Evidence Ledger
- `EV_001` **MOTIF** (rel=0.72): [HIGH_RISK_COUNTERPARTIES | HIGH] Connected within 2 hops to 7 elevated-risk account(s) (top risk score: 0.99). *(Refs: `ACC_01522`, `ACC_01716`, `ACC_00356`, `ACC_02731`, `ACC_00335`, `ACC_00119`)*
- `EV_002` **MOTIF** (rel=0.69): [CIRCULAR_LAUNDERING_CYCLE | CRITICAL] Detected 2 directed cycle(s) returning funds to ACC_00566 (e.g., ACC_01522 -> ACC_00356 -> ACC_00566 -> ACC_01716 -> ACC_01522). *(Refs: `ACC_00356`, `ACC_00566`, `ACC_01522`, `ACC_01716`)*
- `EV_006` **TRANSACTION** (rel=0.65): TX_016181: IN $8,922.08 via WIRE (from ACC_00356) at step 6 (02:00). *(Refs: `TX_016181`, `ACC_00356`)*
- `EV_007` **TRANSACTION** (rel=0.65): TX_016182: OUT $8,315.40 via WIRE (to ACC_01716) at step 7 (00:00). *(Refs: `TX_016182`, `ACC_01716`)*
- `EV_013` **ACCOUNT_RISK** (rel=0.65): Neighbor account ACC_01522 (BUSINESS, KYC tier 1) carries risk score 0.99. *(Refs: `ACC_01522`)*
- `EV_010` **ACCOUNT_RISK** (rel=0.65): Neighbor account ACC_01716 (PERSONAL, KYC tier 2) carries risk score 0.99. *(Refs: `ACC_01716`)*
- `EV_015` **ACCOUNT_RISK** (rel=0.64): Neighbor account ACC_00356 (BUSINESS, KYC tier 1) carries risk score 0.99. *(Refs: `ACC_00356`)*
- `EV_014` **ACCOUNT_RISK** (rel=0.64): Neighbor account ACC_02731 (PERSONAL, KYC tier 1) carries risk score 0.99. *(Refs: `ACC_02731`)*
- `EV_012` **ACCOUNT_RISK** (rel=0.64): Neighbor account ACC_00335 (PERSONAL, KYC tier 1) carries risk score 0.98. *(Refs: `ACC_00335`)*
- `EV_009` **ACCOUNT_RISK** (rel=0.63): Neighbor account ACC_00119 (PERSONAL, KYC tier 2) carries risk score 0.97. *(Refs: `ACC_00119`)*
- `EV_011` **ACCOUNT_RISK** (rel=0.62): Neighbor account ACC_02966 (PERSONAL, KYC tier 3) carries risk score 0.94. *(Refs: `ACC_02966`)*
- `EV_003` **MOTIF** (rel=0.62): [STRUCTURING_SMURFING | HIGH] Observed 2 transactions structured just below the $10,000 reporting threshold totaling $17,237.48. *(Refs: `TX_016181`, `TX_016182`)*

## Recommended Actions
1. Place temporary outbound hold pending Enhanced Due Diligence (EDD).
2. Escalate ring entities and cited transactions for SAR filing review.
3. Freeze shared emulator/VPN-linked mule accounts pending KYC reverification.
