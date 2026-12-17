# Table 1. Main Comparison & Sealed Verification on W5 (Budget = 12)

| Method | Dev Feasible Tput (tok/s) | 1st SLO Step | Dev Crashes | Sealed Tput (tok/s) | Sealed P95 TTFT (ms) | Sealed P95 TPOT (ms) | Sealed SLO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| vLLM Default | 0.0 | N/A | 0.00 | 703.8 | 6219.3 | 149.0 | **FAIL** |
| Random Search | 0.0 | N/A | 6.67 | 775.0 | 1050.7 | 157.9 | **FAIL** |
| Optuna (TPE) | 244.5 | 7.00 | 5.33 | 805.2 | 698.7 | 141.8 | **PASS** |
| Best-Config Warm Start | 0.0 | N/A | 2.67 | 804.0 | 767.4 | 153.1 | **FAIL** |
| Cold-Start Evo (v0) | 0.0 | N/A | 2.33 | 786.8 | 777.4 | 154.2 | **FAIL** |
| Ablation: Exp-Only (v0 ranker) | 726.0 | 5.33 | 0.00 | 799.9 | 700.8 | 145.3 | **PASS** |
| Ours: Full Bi-Level RSI (v4) | 721.4 | 4.00 | 0.00 | 795.8 | 911.1 | 145.5 | **PASS** |
