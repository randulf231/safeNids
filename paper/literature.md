# Literature notes (verified)

Each paper below was read from its full text (PDF) on 2026-12-08. Numbers are copied from the paper,
with the table or section they come from. Nothing here is from memory or a search snippet.

## Papers that use CIC-Modbus-2023 (same dataset as us)

### Galli et al., ITASEC & SERICS 2026: adversarial evasion on our dataset
- D. Galli, G. Gambigliani Zoccoli, D. Bianchini, D. Stabili, M. Marchetti (Univ. Modena and Reggio Emilia).
  "Evading ML Network Intrusion Detection Systems for Modbus TCP with Problem-Space Perturbations."
  Joint National Conference on Cybersecurity (ITASEC & SERICS 2026), CEUR-WS Vol-4198, paper 25, published 2026-04-23.
  https://ceur-ws.org/Vol-4198/paper25.pdf. Code: https://github.com/dimgalli/evading-ml-nids
- Setup:
  - CICFlowMeter flows with more than 80 features. IPs, ports and timestamps are removed.
  - Benign to malicious ratio is 20:1, with an 80:20 stratified split.
  - One binary model is trained per scenario (external device, internal HMI, internal IED).
  - Models are Decision Tree (DT), Random Forest (RF) and Histogram Gradient Boosting (HGB). There is no deep learning.
- Attacks are made in the problem space on the raw pcaps, using Scapy:
  - Jitter: delays malicious packets within the inter-packet gap.
  - Padding: appends 0x00 bytes to the PDU, keeping the packet at 260 bytes or less, and fixes the MBAP length and byte-count fields.
  - Both: jitter and padding combined.
  - The attacker is gray-box: it knows neither the features nor the model.
- Clean F1 (Table 1):
  - External: 1.000 for all three models.
  - HMI: DT 0.842, RF 0.855, HGB 0.857.
  - IED: DT 0.906, RF 0.934, HGB 0.937.
- Detection rate under attack:
  - Static jitter, IED scenario (Table 2): DT 0.020, RF 0.012, HGB 0.000.
  - Static padding, IED scenario (Table 3): DT 0.108, RF 0.034, HGB 0.000.
  - Jitter + padding, External scenario (Table 4): DT 0.235, RF 0.000, HGB 0.247.
  - Overall, detection rate fell below 0.5 in 31 of 45 cases (Abstract).
- The paper evaluates no defense. It does not report latency, throughput or memory.
- **Use for us:** this is the closest prior work. It used the same dataset, the same Modbus constraints (260-byte limit, MBAP length fix) and the same Scapy tooling, and it lists defenses as future work. Our gap: we attack a deep model with gradient attacks under protocol constraints and then **defend** it.

### Omar, arXiv 2605.04250 (May 2026): per-packet CNN on our dataset
- A. Omar (BMT, London). "Binary Image-Based Intrusion Detection for Operational Technology Networks:
  Extending the SPHBI Methodology from IoT to Modbus TCP." arXiv:2605.04250v2, preprint, 2026.
- Setup:
  - 11,389,397 Modbus packets from 58 files. Labels come from hybrid per-attack rules (Table 2). Delay response is excluded.
  - The split is 80/10/10 stratified. All scenarios are pooled.
  - Ten seeds were run on one T4 GPU.
- Results:
  - Binary accuracy: 98.6±0.0% for Approach 2b, which uses 73 parameters (Table 1).
  - Multiclass accuracy: 94.4±2.2% with 56,873 parameters (Table 4).
  - Normal recall is 94.1%, which the paper says is "roughly 63,000 false alarms" (Section 5.2).
- Per-class recall for Approach 2b (Table 5):
  - Brute force 100.0%, frame stacking 99.0%, FDI 100.0% (6 test samples), recon 98.3%, query flooding 95.9%.
  - Payload injection 94.6%, replay 7.9%, length manipulation 3.3% (3 test samples).
- The paper measures no latency or throughput (Section 6.3) and evaluates no adversarial robustness.
- **Use for us:** comparison on accuracy and model size. Our MLP has 49,738 parameters against their 56,873, and our false-positive rate is 0.019% against their 5.9%. Their split is stratified by class rather than by time, so it is not leakage-safe in the same way as ours.

### Russo, Zanasi, Marasco, ITASEC 2024: first DL result on our dataset
- S. Russo, C. Zanasi, I. Marasco (Univ. Bologna). "Feature extraction for anomaly detection in industrial
  control systems." ITASEC 2024, CEUR-WS Vol-3731, paper 22.
- Setup: Zeek features, an LSTM with 128 units, binary labels from heuristics, and a 70/30 split.
- Result: **84.21% accuracy** (Section 5). No F1, cost or robustness numbers are given.
- **Use for us:** this is the earliest DL baseline on the dataset.

## Defense baseline paper (noise injection + adversarial training)

### Le, Cho, Shin, Kim, Sensors 2026
- T.-T.-H. Le, J. Cho, D. Shin, H. Kim. "Toward Adversarial Robustness Network Intrusion Detection Based on
  Multi-Model Ensemble Approach." Sensors 26(8), 2478, 2026. doi:10.3390/s26082478.
- Datasets: RT_IOT2022 and Web_IDS23 (IoT and web traffic, not ICS).
- Models: XGBoost, LightGBM, TabNet, and a Residual MLP with layers [256, 128, 64].
- Attacks (Table 2): Gaussian and Uniform noise, Feature-Mask, Feature-Swap, and FGSM and PGD with ε=0.15 and 10 PGD steps.
- Defense: adversarial training plus Gaussian noise injection during training. The noise is η~N(0,(0.01m)²I) (Eq. 17), plus median filtering and an Isolation Forest.
- Residual MLP results (Table 3):
  - RT_IOT2022: clean accuracy goes from 0.987 to 0.980, and average attacked accuracy from 0.944 to 0.970.
  - Web_IDS23: clean accuracy goes from 0.978 to 0.963, and average attacked accuracy from 0.760 to 0.861.
- Cost (Section 5.7):
  - Inference overhead is about 0.05 to 0.15 s.
  - Training the defended MLP on Web_IDS23 takes about 4830.3 s.
- The authors note that "adversarial-training-only or ensemble-only variants often dominate the full defense" (Section 6.2).
- **Use for us:** this is our citation for the **noise-injection** baseline and for adversarial training. Its MLP has the same hidden sizes as ours.

## Dataset paper (cited by both Galli and Omar)
- K. Boakye-Boateng, A. A. Ghorbani, A. H. Lashkari. "Securing substations with trust, risk posture, and
  multi-agent systems: A comprehensive approach." 20th Annual Int. Conf. on Privacy, Security and Trust
  (PST), IEEE, 2023, pp. 1-12. doi:10.1109/PST58708.2023.10320154.
  Checked on IEEE Xplore (abstract only; full text needs a sign-in). The abstract says the trust model on a
  Docker substation testbed was robust "against all attacks except for the baseline replay and delay response
  attacks". Those are the two families our MLP also finds hardest to evade with (0% PGD evasion), but for
  the opposite reason: they look like normal traffic, so the attacker has nothing to hide.

## Adversarial ML on smart-grid protocols (full text read)

### Teryak, Albaseer, Abdallah, Al-Kuwari, Qaraqe, IEEE OJIES 2023 (open access)
- "Double-Edged Defense: Thwarting Cyber Attacks and Adversarial Machine Learning in IEC 60870-5-104
  Smart Grids", IEEE Open J. Ind. Electron. Soc., vol. 4, 2023, doi 10.1109/OJIES.2023.3336234. CC BY.
- Data: IEC 60870-5-104 traffic from the Brno University ICS dataset (2022), which had no labels; they
  labelled it from attack timestamps (same problem we had). 11 attack types. Min-max normalised features.
- Model: hierarchical MLP (binary model, then an 11-class attack model). Binary model: 100% accuracy;
  attack model: 98.87% accuracy, macro-F1 99%.
- Attacks: FGSM, PGD, C&W via the Torchattacks library, directly on the normalised feature vector. No
  protocol or feasibility constraints are described.
- Results: the binary model is reported as "inherently resistant to all three attacks"; the attack-type
  model loses almost 30% accuracy. Adversarial training helped against FGSM and PGD but not C&W.
  Defensive distillation: FGSM 77.5% to 96%, PGD 73.8% to 92%, C&W 70.3% to 99%, clean 99.4%.
- Gap vs us: different protocol (IEC 104, not Modbus); unconstrained feature-space perturbations (an
  attacker could not actually send most of them); the binary benign/attack decision, which is the one that
  matters for evasion, was not hurt; no seeds or std reported; no latency numbers.

### Mutua, Nadjm-Tehrani, Matousek, "Penetrating the Power Grid" (author copy, 2024)
- Author copy at ida.liu.se/labs/rtslab/publications/2024/nelson.pdf (Brno Univ. of Technology and
  Linkoping Univ.). Published version is a Springer chapter, doi 10.1007/978-3-031-84260-3_15 (venue not
  checked; cite the author copy).
- Data: Mississippi State Univ. / ORNL power-system dataset (PMU measurements + logs, 128 features). Not a
  packet dataset. Flow-based NIDS assumed.
- Models: Random Forest, XGBoost, Naive Bayes. Grey-box attacker: knows the features and data, not the
  model; crafts FGSM and JSMA on a surrogate and relies on transfer.
- Results: FGSM at eps=0.45 drops XGBoost 94.64% to 72.03%, RF 84.73% to 68.02%, NB 57.42% to 32.05%.
  JSMA: XGBoost to 70.90%, RF to 64.16%, NB to 29.34%.
- Their critique of earlier work (Sec. 2.5) matches our motivation: earlier studies ignored traffic domain
  constraints, let the attacker change any feature, and assumed white-box access.
- Gap vs us: no defense evaluated (future work); tree/Bayes models, not deep; measurement dataset, not
  Modbus packets; single run.

## IEEE Xplore hits read at abstract level only (paywalled; cite only what the abstract says)
- Mumrez, Sanchez, Elbez, Hagenmeyer, "On Evasion of Machine Learning-based Intrusion Detection in Smart
  Grids", IEEE SmartGridComm 2023, doi 10.1109/SmartGridComm57358.2023.10333966. Modbus/TCP testbed
  (recon, on-the-fly data modification, DoS), ML IDS prototype, discusses evasion in the Modbus TCP problem
  space; dataset released. Most relevant paywalled paper. No open copy found (OpenAlex lists none).
- Kumar, Srivastava, IEEE CONECCT 2026, doi 10.1109/CONECCT68978.2026.11700697. FGSM, PGD, GAN attacks
  on Bot-IoT and a Modbus dataset; VAE denoising + robust classifier; average F1 0.734 / 0.690; claims
  "over 250% improvement against PGD attacks on Modbus" over standard adversarial training.
- Asif et al., IEEE PESGM 2025, doi 10.1109/PESGM52009.2025.11225385. PMU data, FGSM/BIM/PGD/MIM against
  RNN-LSTM and CNN-LSTM IDS; GAN-LSTM proposed; IEEE 39-bus on OPAL-RT.
- Alcober, Pangan, Wang, IEEE CCWC 2026, doi 10.1109/CCWC67433.2026.11393828. GAN purification of
  adversarial perturbations for ICS IDS. Abstract gives no numbers.
- Ahlawat, Goel, ICSCSS 2026, doi 10.1109/ICSCSS69635.2026.11645896. Adversarial detector that switches
  between a plain and an adversarially trained model. Generic NIDS, no numbers in abstract.
- Pasikhani et al., IEEE TDSC 2026, doi 10.1109/TDSC.2026.3651404. DRL attacker that evades AI defenses
  in a water-treatment ICS. Different threat (process-level), not packet features.

## Not usable yet (could not read the full text, so not cited)
- Several papers were behind paywalls and are not cited:
  - ADVIS-G (Springer article, doi 10.1007/s13218-026-00905-3).
  - SA-CRT (Springer article, doi 10.1007/s44196-026-01328-6).
  - Ensemble defense paper (Scientific Reports, doi 10.1038/s41598-025-94023-z).
- Two more were seen in Galli's reference list but not opened:
  - Liu et al., "Adversarial sample attacks and defenses based on LSTM-ED in ICS" (Computers & Security, 2024).
  - Khaw et al., autoencoder evasion in power systems (Energy and AI, 2024).
  They are candidates if a library copy can be found.

## Comparison matrix plan (guidelines: at least 2 papers from 2023-2026)

| Metric | SafeNIDS (ours) | Omar 2026 | Galli 2026 | Russo 2024 | Le 2026 (MLP) |
|---|---|---|---|---|---|
| Dataset | CIC-Modbus-2023 | same | same | same | RT_IOT2022 / Web_IDS23 |
| Model | MLP | CNN | DT/RF/HGB | LSTM | Residual MLP |
| Clean detection | F1 0.997 | binary acc 98.6% | F1 0.84-1.00 | acc 84.21% | acc 0.987 / 0.978 |
| Params | 49,738 | 56,873 (multiclass) | n/a | n/a | n/a |
| Latency / throughput | 0.39 ms / 492 Kpps | not measured | not reported | not reported | inference overhead 0.05-0.15 s |
| Under attack | targeted PGD-100 at eps=4 evades 21.8±24.7% (5 seeds, white-box, constrained) | not evaluated | detection rate down to 0.000 | not evaluated | 0.760 to 0.944 avg attacked acc |
| Defense | worst case AT 1.1±1.1%, noise 3.5±4.7% | none | none | none | AT + noise: 0.861 / 0.970 |
| Seeds | 5 | 10 | 1 | 1 | repeated runs |

Extra adversarial rows (different protocol/data, so for context only):

| Metric | Teryak 2023 (IEC 104) | Mutua 2024 (MSU/ORNL power data) |
|---|---|---|
| Model | hierarchical MLP | RF / XGBoost / NB |
| Clean | binary 100% acc; attack-type 98.87% | acc 84.73 / 94.64 / 57.42% |
| Attack | FGSM/PGD/C&W, unconstrained, white-box | FGSM/JSMA, grey-box transfer |
| Under attack | binary unaffected; attack-type about -30% | XGB to 72.03% (FGSM eps 0.45) |
| Defense | distillation: PGD 73.8 to 92% | none |

Notes for fairness:
- Metrics differ across papers (accuracy, F1, detection rate) and so do the splits. The paper text must say this plainly and must not rank papers on a single number.
- Our time-based split is stricter than a stratified random split.

## Added 2026-12-10 (instructor deadline: >=20 refs from 2023-2026)
Read at abstract / publisher-page level only (no full text). Bib metadata checked on Crossref by DOI.
Cite only what is written here.
- ADVIS-G, Acharya, Al Sardy, Muhammad, German, KI - Kuenstliche Intelligenz 40(1):55-77, 2026, doi 10.1007/s13218-026-00905-3.
  Instructor-confirmed baseline. Abstract: classifier trained on session images from a DNP3 dataset, macro-F1
  above 96%; adversarial defense "significantly enhances" robustness. Companion repo cs7org/ADVIS-G: MobileNet/ResNet
  on session images, adversarially trained. No numbers under attack available to us.
- Kumar & Srivastava, CONECCT 2026 (title: "Robust Anomaly Detection in Cyber-Physical Systems under Multi-Attack
  Adversarial Threats"). Instructor-confirmed baseline. See notes above.
- Asif et al. PESGM 2025; Alcober et al. CCWC 2026; Ahlawat & Goel ICSCSS 2026; Pasikhani et al. TDSC 2026: see above; titles now in refs.bib.
- Boakye-Boateng, Ghorbani, Lashkari: PST 2023 (dataset origin) and the journal version, Smart Cities 7(1):99-140,
  "Implementation of a Trust-Based Framework for Substation Defense in the Smart Grid" (Docker multi-agent substation testbed).
- Alotaibi & Rassam, Future Internet 15(2):62, 2023. Survey of adversarial attacks on IDS and defenses.
- Khaw, Jahromi, Arani, Kundur, Energy and AI 17:100381, 2024. White-box evasion of autoencoder detectors for
  transmission protective relays; naive seeds fail, so crafting evasive samples is non-trivial.
- Liu, Xu, Yang, Zhao, Li, Computers & Security 140:103750, 2024. Notes that ICS adversarial samples often violate
  protocol specifications; LSTM-ED attack cuts precision by 66.26% on average; LSTM-FWED defense +21.83% AUC.
- AlHaddad et al., Sensors 23(17):7464, 2023. CNN+GRU ensemble for DDoS in smart grid, 99.86% accuracy.
- Mohammed et al., PLOS ONE 20(1):e0316536, 2025. PSO+GWO feature selection, CNN-LSTM, FDIA on the ICS power-system dataset.
- Kotsiopoulos et al., Int. J. Inf. Security 24(4):157, 2025. ResNet50 + active learning on Modbus/TCP, SDN mitigation; own dataset.
- Amer, Al-rimy, El-Sappagh, JISA 89:103990, 2025. NFA model of Modbus frame sequences; reported to beat sequence DL models.
- Lamberts et al., J. Systems Research 3(1), 2023. SoK of 609 industrial IDS papers: ~1.3 datasets per paper, ambiguous metrics.
- Abdi, Albaseer, Abdallah, IEEE IoT-J 11(9):16398-16421, 2024. Survey of DL for proactive smart-grid cyber defense.
- Simonetto, Ghamizi, Cordy, NeurIPS 2024: CAA/CAPGD constrained attack for tabular DL (beats prior attacks in 17 of 20 settings);
  TabularBench (NeurIPS 2024 D&B): ignoring domain constraints overestimates/misjudges robustness; 200+ models, 7 defenses.


## Baseline papers, read in full (PDFs in paper/baselines/, 2026-12-10)

- **ADVIS-G (Acharya et al., KI 2026, 10.1007/s13218-026-00905-3).** Kelli et al. DNP3 dataset, CICFlowMeter
  sessions turned into 138x256 images; stratified 75/25 random split (~28.9k / ~9.6k); MobileNetV3-L, 9 classes.
  Clean macro-F1 0.966, micro-F1 0.987 (raw images). Attacks FGSM, BIM, MIM, eps in [0, 0.5] on pixels, white-box,
  not protocol-aware (their own words in limitations). Defense: adversarial training (FGSM/BIM, eps 0.01-0.1)
  plus U-Net / RDU-Net autoencoder "blocking". MIM eps 0.1: baseline ~0.5, AT ~0.7, RDU-Net ~0.92, U-Net ~0.9.
  Adversarial detection AUC 0.914 (RDU-Net). FPS on RTX 2080 Ti: MobileNet ~5,300, U-Net ~1,200, RDU-Net 67.
  No seeds/repeats reported. Code: github.com/cs7org/ADVIS-G.
- **Kumar & Srivastava (CONECCT 2026, 10.1109/CONECCT68978.2026.11700697).** Bot-IoT (10 features, SMOTE) and a
  gas-pipeline Modbus dataset (8 features), NOT CIC-Modbus-2023. MinMax scaling, random 70/30 split, TensorFlow.
  Attacks FGSM, PGD (Linf, 20 steps), uniform noise, GAN, Gaussian; unconstrained in [0,1] feature space.
  Defenses: regularized MLP baseline, adversarial training (10/20/30% adversarial), VAE OOD denoising, and
  combined VAE + joint classifier. Modbus mean F1 (over attacks and eps): baseline 0.629+-0.317, AT3 0.665,
  combined 0.690+-0.234; at eps 0.3 F1 0.519 -> 0.769. Bot-IoT: 0.595 -> 0.734. No clean-only score, no latency
  numbers (left to future work), no seeds. Code: github.com/kvishal29/Project-A.
