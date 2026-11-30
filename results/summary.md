| label | dtype | attention | cache | int8 | new tokens | TTFT (s) | decode tok/s | weight MiB | peak GPU MiB |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| v0.1.0 | fp32 | manual | none | False | 128 | 0.0058 | 165.13 | 216.05 | 229.61 |
| v0.2.0 | fp32 | manual | kv | False | 128 | 0.0058 | 175.15 | 216.05 | 229.20 |
| v0.3.0 | bf16 | manual | kv | False | 128 | 0.0067 | 154.15 | 108.02 | 120.67 |
| v0.4.0 | bf16 | sdpa | kv | False | 128 | 0.0052 | 216.56 | 108.02 | 120.27 |
| v0.5.0 | bf16 | sdpa | kv | True | 128 | 0.0060 | 178.04 | 60.13 | 77.37 |
