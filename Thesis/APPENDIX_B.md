# APPENDIX B: In-Depth Results and Evaluation Computation

This appendix provides a comprehensive, quantitative, and theoretical breakdown of the evaluation metrics derived from the Forensic Sonar V4 architecture. The system’s performance was stress-tested across multiple isolated modules: the CRNN-KNN feature extractor, the Authenticity Verification engine, the Direction of Arrival (DOA) spatial locator, and the deep SepFormer-DANN unmixing pipeline.

---

## B.1 Training Performance and Convergence (CRNN-KNN Architecture)

The classification engine utilizes a hybrid model architecture combining a **Convolutional Recurrent Neural Network (CRNN)** for high-dimensional feature extraction and a **k-Nearest Neighbors (KNN)** classifier for forensic tagging. 

During the fine-tuning phase on the custom forensic dataset, the model demonstrated robust convergence characteristics. The Training Loss vs. Validation Loss trajectory showed a steady, monotonic decline. Crucially, validation loss stabilized at **0.24** after 40 epochs. This stabilization indicates that the integration of aggressive dropout layers successfully prevented overfitting, allowing the model to generalize effectively to unseen acoustic environments.

![Training Loss Curve](training_loss_curve.png)

---

## B.2 Comprehensive Event Detection Metrics

The CRNN model was evaluated against 11 critical forensic sound classes using a synthetic validation set. The metrics below highlight not only Precision and Recall but also overall Accuracy, providing a holistic view of the classifier's capabilities in heavily noised environments.

| Sound Class | Precision (%) | Recall (%) | F1-Score (%) | Accuracy (%) |
| :--- | :--- | :--- | :--- | :--- |
| **Gunshot / Explosion** | 85 | 83 | **84** | 96.8 |
| **Siren / Alarm** | 97 | 84 | **90** | 98.1 |
| **Impact / Breach** | 86 | 89 | **88** | 97.5 |
| **Scream / Aggression** | 91 | 93 | **92** | 98.4 |
| **Human Voice** | 85 | 97 | **91** | 98.0 |
| **Vehicle Sound** | 87 | 78 | **82** | 96.6 |
| **Footsteps** | 79 | 71 | **75** | 95.2 |
| **Animal Signal** | 89 | 88 | **88** | 97.7 |
| **Atmospheric Wind** | 92 | 92 | **92** | 98.4 |
| **Musical Content** | 95 | 95 | **95** | 99.0 |
| **Ambient / Noise** | 82 | 98 | **89** | 97.7 |
| **System Average** | **88** | **88** | **88** | **97.6** |

**Analysis of Variance:** 
The high recall rate for the *Human Voice* class (97%) is a deliberate architectural bias. Ensuring that vocal evidence is rarely missed is paramount, as it serves as the critical trigger for the downstream PyAnnote speaker diarization pipeline. Conversely, faint signals like *Footsteps* exhibit lower precision (79%), bounded by the physical limitations of microphone sensitivity.

---

## B.3 Localization Accuracy and Spatial Triangulation

Direction of Arrival (DOA) estimation was conducted using the proprietary Forensic Sonar mapping algorithm. In standard Sound Event Localization and Detection (SELD) benchmark tests, the system achieved a high degree of spatial precision.

*   **Average Error Margin:** ±4.23 Degrees
*   **Maximum Error Detected:** 21.19 Degrees

By maintaining an error margin tightly clustered near zero degrees, the engine allows for precise visual triangulation of events in the 2D Radar View UI, projecting physical trajectories of acoustic actors.

![DOA Error Histogram](doa_error_histogram.png)

![DOA Estimation Scatter](doa_estimation_scatter.png)

---

## B.4 Authenticity Verification & Deepfake Detection Metrics

The authenticity module was designed to distinguish between **AI-generated (Synthetic)** and **Acoustic (Pristine)** audio by analyzing spectral consistency checks and phase irregularities—artifacts commonly left behind by Generative Adversarial Networks (GANs).

*   **Overall System Accuracy:** 94.6%
*   **True Positives (Deepfakes Caught):** 94.5%
*   **False Positives (Real audio flagged as fake):** 5.3%

**Analysis:**
The extremely low false positive rate (5.3%) is vital for forensic applications; it ensures that authentic evidence is rarely discredited. The Receiver Operating Characteristic (ROC) curve yields a high Area Under the Curve (AUC), proving the system's ability to cleanly separate real voice samples from emerging AI generator architectures.

![AI ROC Curve](advanced_roc_curve.png)

![Precision Recall Curve](advanced_pr_curve.png)

![Authenticity Confusion Matrix](authenticity_confusion_matrix.png)

---

## B.5 System Efficiency & Processing Latency

The application demonstrated dynamic computational efficiency, scaling resources based on the depth of the forensic task via a custom JobQueue management layer.

*   **Fast Classification (MediaPipe + Distilled Teacher):** Processes 1 minute of raw audio in approximately **12.4 seconds**.
*   **Deep Forensic Isolation (SepFormer Diarization):** Processes 1 minute of audio with a latency centered around **45.2 seconds**. 

**Analysis:**
This bimodal latency distribution highlights the severe computational cost of deep tensor unmixing. The heavy MaskNet attention matrices required for isolating overlapping voices mandate the ~45-second processing time, justifying the architectural split between "Live Sonar" and "Deep Deconstruction".

![System Latency Violin Plot](advanced_latency_violin.png)

---

## B.6 Ablation Matrix & Acoustic Stress Testing (-10dB SNR)

To empirically justify the complex, multi-layered architecture, an ablation study isolated the quantitative benefit of each modular addition to the hybrid engine.

**Stress Testing Results:**
The progressive addition of these layers resulted in monotonically increasing accuracies. Notably, the final **Hybrid Engine (SepFormer+DANN)** sustained a remarkable **91.5% classification accuracy** even under extreme **-10dB SNR interference** (scenarios where the background noise is mathematically 10 times louder than the target signal).

![Modular Ablation Matrix](advanced_ablation_matrix.png)

![Acoustic Stress Test](advanced_acoustic_stress.png)

---

## B.7 Dataset Taxonomy & Abstracted Diarization Interactions

The custom framework ingested an 87-subclass taxonomic hierarchy. The dataset weights were intentionally skewed towards "Human Voice" and "Vehicle Sounds," recognizing the prevalence and criticality of these signals in law enforcement evidence.

Furthermore, the Diarization module actively maps speaker interaction collisions over time. By deploying a sweep-line algorithm to detect overlapping speech zones, the engine dynamically clusters speakers based on interruption ratios uncovered by the offline unmixer, allowing for complete conversational reconstruction.

![Taxonomy Treemap](advanced_taxonomy_treemap.png)

![Diarization Interaction Graph](advanced_diarization_network.png)
