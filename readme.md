\# ACO-Voter: Fault-Tolerant IoT Intrusion Detection



An adaptive Intrusion Detection System (IDS) for IoT networks using \*\*Ant Colony Optimization (ACO)\*\* to dynamically assign trust to multiple classifier variants under fault conditions.



\## Key Idea



Traditional N-Version Programming (NVP) systems rely on \*\*static majority voting\*\*, which fails when one classifier becomes faulty.



This project introduces ACO-Voter, where:

\- Each model is assigned a \*\*pheromone-based trust score\*\*

\- Trust increases when predictions agree with consensus

\- Trust decays when models behave inconsistently

\- Faulty models are automatically isolated and can recover over time





\## Results



\- \*\*+36.6% recall improvement under permanent fault conditions  

\- Faster fault isolation (≤ 183 packets)  

\- Consistent gains across cross-validation  



ACO-Voter outperforms traditional majority voting in all tested fault scenarios.



\## Methodology



\- 3 independent models:

&#x20; - Random Forest  

&#x20; - Linear SVM  

&#x20; - MLP  



\- Dataset:

&#x20; - DNN-EdgeIIoT (IoT attack dataset)



\- Key components:

&#x20; - Parallel model execution

&#x20; - Fault injection (Byzantine scenarios)

&#x20; - ACO-based adaptive voting

&#x20; - Performance benchmarking (ROC, F1, Recall)



\## ACO Update Rule



τᵢ(t+1) = (1 − ρ) · τᵢ(t) + Q · Jᵢ(t)



\- ρ = evaporation rate  

\- Q = reward factor  

\- Jᵢ(t) = agreement with consensus  



\## Project Structure

├── final\_final.py

├── README.md

├── figures/

└── models/



\## Setup

pip install scikit-learn numpy pandas matplotlib seaborn scipy imbalanced-learn

&#x20;Run

python final\_final.py

