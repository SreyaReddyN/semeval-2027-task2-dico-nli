# DiCo-NLI results

Dev = official dev split (our test set, never used for selection or tuning). Val = held-out part of train, used for checkpoint selection and the NEG threshold (tau).

## All systems

| System | Method | tau | Dev wF1 | Dev SoftCons | Dev HardCons | Dev NEG preds | Val mean |
|---|---|---|---|---|---|---|---|
| base__t1__s1 | single |  | 0.8268 | 0.8773 | 0.8267 | 123 | 0.8681 |
| base__t1__s1 | single+neg | 0.95 | 0.8102 | 0.9025 | 0.8412 | 90 | 0.8775 |
| base__t1__s1 | bidir |  | 0.8208 | 0.9097 | 0.8412 | 124 | 0.8966 |
| base__t1__s1 | bidir+neg |  | 0.8208 | 0.9097 | 0.8412 | 124 | 0.8966 |
| base__t1__s2 | single |  | 0.8206 | 0.9061 | 0.8484 | 102 | 0.8599 |
| base__t1__s2 | single+neg | 0.9 | 0.8046 | 0.9603 | 0.8845 | 49 | 0.8693 |
| base__t1__s2 | bidir |  | 0.8081 | 0.9278 | 0.8556 | 100 | 0.8799 |
| base__t1__s2 | bidir+neg | 0.75 | 0.8015 | 0.9531 | 0.8700 | 77 | 0.8974 |
| base__t1__s42 | single |  | 0.8159 | 0.8556 | 0.8123 | 128 | 0.8582 |
| base__t1__s42 | single+neg | 0.95 | 0.8097 | 0.8700 | 0.8195 | 110 | 0.8679 |
| base__t1__s42 | bidir |  | 0.8172 | 0.9025 | 0.8375 | 127 | 0.8697 |
| base__t1__s42 | bidir+neg | 0.7 | 0.8143 | 0.9097 | 0.8448 | 118 | 0.8871 |
| base_s2_ce__t1__s42 | single |  | 0.8121 | 0.8556 | 0.8087 | 132 | 0.8611 |
| base_s2_ce__t1__s42 | single+neg | 0.95 | 0.8145 | 0.8736 | 0.8195 | 120 | 0.8809 |
| base_s2_ce__t1__s42 | bidir |  | 0.8166 | 0.8953 | 0.8375 | 130 | 0.8945 |
| base_s2_ce__t1__s42 | bidir+neg | 0.65 | 0.8180 | 0.9061 | 0.8448 | 122 | 0.8961 |
| base_s2_ce_noflip__t1__s42 | single |  | 0.8143 | 0.8484 | 0.7978 | 138 | 0.8536 |
| base_s2_ce_noflip__t1__s42 | single+neg | 0.65 | 0.8168 | 0.8520 | 0.8014 | 134 | 0.8579 |
| base_s2_ce_noflip__t1__s42 | bidir |  | 0.8149 | 0.8917 | 0.8303 | 135 | 0.8737 |
| base_s2_ce_noflip__t1__s42 | bidir+neg | 0.95 | 0.8213 | 0.9242 | 0.8520 | 112 | 0.8848 |
| base_s2_cejs__t1__s42 | single |  | 0.8122 | 0.8592 | 0.8087 | 134 | 0.8554 |
| base_s2_cejs__t1__s42 | single+neg | 0.95 | 0.8121 | 0.8700 | 0.8159 | 124 | 0.8776 |
| base_s2_cejs__t1__s42 | bidir |  | 0.8155 | 0.8917 | 0.8339 | 133 | 0.8833 |
| base_s2_cejs__t1__s42 | bidir+neg | 0.85 | 0.8180 | 0.9061 | 0.8448 | 122 | 0.8927 |
| base_s2_cejs_noflip__t1__s42 | single |  | 0.8139 | 0.8520 | 0.7978 | 137 | 0.8528 |
| base_s2_cejs_noflip__t1__s42 | single+neg | 0.8 | 0.8131 | 0.8556 | 0.8014 | 130 | 0.8577 |
| base_s2_cejs_noflip__t1__s42 | bidir |  | 0.8149 | 0.8917 | 0.8303 | 135 | 0.8761 |
| base_s2_cejs_noflip__t1__s42 | bidir+neg | 0.95 | 0.8213 | 0.9242 | 0.8520 | 112 | 0.8879 |
| mnli_base__t1__s1 | single |  | 0.8425 | 0.8845 | 0.8484 | 116 | 0.8764 |
| mnli_base__t1__s1 | single+neg | 0.6 | 0.8435 | 0.8881 | 0.8520 | 113 | 0.8769 |
| mnli_base__t1__s1 | bidir |  | 0.8472 | 0.9242 | 0.8700 | 118 | 0.8965 |
| mnli_base__t1__s1 | bidir+neg | 0.85 | 0.8358 | 0.9495 | 0.8917 | 88 | 0.9149 |
| mnli_base__t1__s2 | single |  | 0.8108 | 0.8520 | 0.8123 | 117 | 0.8626 |
| mnli_base__t1__s2 | single+neg | 0.55 | 0.8127 | 0.8520 | 0.8123 | 112 | 0.8690 |
| mnli_base__t1__s2 | bidir |  | 0.8150 | 0.9134 | 0.8484 | 115 | 0.8999 |
| mnli_base__t1__s2 | bidir+neg | 0.65 | 0.8184 | 0.9386 | 0.8700 | 94 | 0.9129 |
| mnli_base__t1__s42 | single |  | 0.8312 | 0.8664 | 0.8267 | 122 | 0.8582 |
| mnli_base__t1__s42 | single+neg | 0.85 | 0.8303 | 0.8736 | 0.8339 | 116 | 0.8681 |
| mnli_base__t1__s42 | bidir |  | 0.8472 | 0.9134 | 0.8664 | 125 | 0.8913 |
| mnli_base__t1__s42 | bidir+neg | 0.95 | 0.8348 | 0.9386 | 0.8809 | 98 | 0.8966 |
| base__t1__ensemble_1-2-42 | single |  | 0.8303 | 0.8809 | 0.8339 | 124 | 0.8665 |
| base__t1__ensemble_1-2-42 | single+neg | 0.65 | 0.8294 | 0.9061 | 0.8520 | 100 | 0.8820 |
| base__t1__ensemble_1-2-42 | bidir |  | 0.8177 | 0.8989 | 0.8412 | 127 | 0.8919 |
| base__t1__ensemble_1-2-42 | bidir+neg | 0.65 | 0.8226 | 0.9386 | 0.8700 | 96 | 0.8957 |
| mnli_base__t1__ensemble_1-2-42 | single |  | 0.8373 | 0.8736 | 0.8375 | 121 | 0.8844 |
| mnli_base__t1__ensemble_1-2-42 | single+neg | 0.7 | 0.8403 | 0.8989 | 0.8628 | 103 | 0.8919 |
| mnli_base__t1__ensemble_1-2-42 | bidir |  | 0.8538 | 0.9206 | 0.8773 | 120 | 0.8979 |
| mnli_base__t1__ensemble_1-2-42 | bidir+neg | 0.8 | 0.8297 | 0.9495 | 0.8953 | 83 | 0.9166 |

## Mean ± std over seeds (single runs only)

| Experiment | Track | Method | Seeds | Dev wF1 | Dev SoftCons | Dev HardCons |
|---|---|---|---|---|---|---|
| base | 1 | bidir | 3 | 0.8154 ± 0.0065 | 0.9133 ± 0.0130 | 0.8448 ± 0.0096 |
| base | 1 | bidir+neg | 3 | 0.8122 ± 0.0098 | 0.9242 ± 0.0251 | 0.8520 ± 0.0157 |
| base | 1 | single | 3 | 0.8211 ± 0.0055 | 0.8797 ± 0.0253 | 0.8291 ± 0.0182 |
| base | 1 | single+neg | 3 | 0.8082 ± 0.0031 | 0.9109 ± 0.0457 | 0.8484 ± 0.0331 |
| mnli_base | 1 | bidir | 3 | 0.8365 ± 0.0186 | 0.9170 ± 0.0062 | 0.8616 ± 0.0116 |
| mnli_base | 1 | bidir+neg | 3 | 0.8297 ± 0.0098 | 0.9422 ± 0.0063 | 0.8809 ± 0.0109 |
| mnli_base | 1 | single | 3 | 0.8282 ± 0.0161 | 0.8676 ± 0.0163 | 0.8291 ± 0.0182 |
| mnli_base | 1 | single+neg | 3 | 0.8288 ± 0.0155 | 0.8712 ± 0.0182 | 0.8327 ± 0.0199 |
