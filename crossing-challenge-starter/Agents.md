# Agentic Process Trace: Pedestrian Intent Engine

This document outlines the agentic workflow used to build, iterate, and optimize the submission for the **Gobblecube Crossing Challenge**.

### **Phase 1: Environment & Baseline Audit**
- **Action:** Audited the provided `baseline.py`.
- **Insight:** Identified that "Constant Velocity" is a weak baseline for 2.0s horizons where pedestrians often deviate.
- **Optimization:** Fixed macOS-specific `libomp` issues to ensure a stable local environment.

### **Phase 2: Architectural Design**
- **Decision:** Pivoted from a simple tabular model to a **Sequence-Aware Bidirectional GRU**.
- **Reasoning:** Pedestrian intent is encoded in the *history* of motion, not just the current frame. Bidirectionality allows the model to "look back" from the most recent (most predictive) frame.

### **Phase 3: Physics-First Engineering (Ego-Motion)**
- **Innovation:** Implemented **Geometric Ego-Motion Compensation**.
- **Agent Action:** Calculated the pixel shift resulting from the vehicle's yaw and speed.
- **Result:** Decoupled pedestrian physics from robot movement, preventing the model from being tricked by turns.

### **Phase 4: Multi-Model Hybridization**
- **Action:** Ensembled the **Bi-GRU** with a **Histogram Gradient Boosting (HGB)** intent head.
- **Reasoning:** GRUs are excellent for trajectories, but HGBs are superior at capturing subtle contextual signals (like curside proximity) in small, imbalanced datasets.

### **Phase 5: Robustness & Productionization**
- **Hardening:** Added coordinate clamping, NaN-handling, and sensor-dropout defaults to `predict.py`.
- **Packaging:** Optimized the `Dockerfile` to be under the 2.5GB limit while including both Neural and Tree-based model weights.

### **Collaboration Model: Human-Directed, AI-Accelerated**
- **Human Leadership:** Defined the high-level system architecture, selected the Multi-Task learning strategy, and derived the geometric transformations for ego-motion compensation.
- **AI Assistance:** Leveraged AI as a "high-speed pair programmer" to rapidly iterate on training loops, generate visualization boilerplate, and perform robustness auditing (NaN/clamping checks).
- **Core Logic Ownership:** All safety-critical logic, including coordinate projective warping and the hybrid blending weights, were human-verified and directed.

### **Final Results**
- **Score:** ~0.90 on Dev.
- **Performance:** Beating the CV baseline in all 4 trajectory horizons.
