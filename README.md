# Reinforcement Learning for Student Retention

## 1. Project Overview

This project investigates the application of Machine Learning (ML) and Reinforcement Learning (RL) techniques to student retention in higher education.

The research explores whether reinforcement learning agents can learn when and how to provide support to students who may be at risk of dropping out. It also compares the performance of tabular Q-learning and Deep Q-Networks (DQN) within a simulated student-support environment under a limited intervention budget.

The project combines supervised machine learning for predicting student dropout risk with reinforcement learning for selecting potential student-support interventions.

## 2. Research Question

Can a reinforcement learning agent learn when and how to support at-risk students using only first-semester information, and does Deep Q-Learning reduce simulated dropout risk more effectively than tabular Q-learning under a limited intervention budget?

## 3. Machine Learning Algorithms

### 3.1 Logistic Regression

Logistic Regression is a supervised machine learning algorithm used to estimate the probability of student dropout. It provides a baseline predictive model for identifying students who may require additional support.

### 3.2 HistGradientBoostingClassifier

HistGradientBoostingClassifier is a supervised learning algorithm used as an alternative dropout-risk prediction model. It uses gradient boosting to learn patterns in student data and estimate dropout risk.

### 3.3 Tabular Q-learning

Tabular Q-learning is a model-free reinforcement learning algorithm that learns action-selection strategies through interaction with an environment. In this project, it learns which student-support actions to select while working within a limited intervention budget.

### 3.4 Deep Q-Network (DQN)

Deep Q-Networks extend Q-learning by using a neural network to approximate action-value functions. The implementation explores whether a neural-network-based approach can learn effective intervention strategies in the simulated student-support environment.

## 4. Dataset

The project uses the Student Dropout and Academic Success dataset, sourced from Kaggle.

https://www.kaggle.com/datasets/vedauv/student-dropout-and-academic-success-12k

The dataset contains 12,000 synthetic student records.

Student information from the first semester is used to estimate dropout risk. Later academic outcomes, including second-semester GPA and final GPA, are excluded from the predictive features to reduce data leakage.

The dataset is divided into training and testing subsets using a stratified 80/20 split.

## 5. Methodology

The research follows several experimental stages.

1. Data loading and preprocessing.
2. Training and evaluation of supervised dropout-risk prediction models.
3. Development of a simulated student-support environment.
4. Training of tabular Q-learning and Deep Q-Network agents.
5. Comparison against baseline strategies.
6. Evaluation under different simulated intervention-effect scenarios.
7. Analysis of performance and fairness across student subgroups.

The simulated environment includes a limited intervention budget and several possible support actions.

- No additional support.
- Academic support.
- Financial support.
- Wellbeing support.

The reinforcement learning agents interact with the environment to learn intervention strategies over multiple episodes.

## 6. Experimental Evaluation

The algorithms are evaluated using appropriate predictive and reinforcement learning performance measures.

The experiment also considers multiple random seeds, baseline strategies and different simulated intervention-effect scenarios.

The reinforcement learning approaches are compared to investigate their performance under the same intervention budget and experimental conditions.

Results, generated figures and other experimental outputs are saved in the `results` directory.

## 7. Project Structure

```text
student-retention-reinforcement-learning/
│
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── student_dropout.csv
│
└── results/
    └── Generated experiment outputs
```

## 8. Installation and Requirements

Python 3 is required to run this project.

The required Python libraries are listed in `requirements.txt`.

- NumPy
- Pandas
- Scikit-learn
- SciPy
- Matplotlib

Install the dependencies by running the following command.

```bash
pip install -r requirements.txt
```

## 9. Running the Project

From the project directory, execute the following command.

```bash
python main.py
```

The program loads the dataset, trains the supervised machine learning models, runs the reinforcement learning experiments and generates the corresponding results.

## 10. Research Limitations

The reinforcement learning environment is simulated. Intervention effects are manually specified assumptions rather than effects learned from real student intervention records.

Consequently, the results demonstrate algorithm behaviour within the simulated environment and should not be interpreted as evidence that the interventions will reduce actual university dropout rates.

The dataset is synthetic, which also limits the generalisation of findings to real student populations.

Further research could investigate real-world student intervention data and evaluate whether the learned strategies generalise to actual higher education settings.

## 11. Use of Artificial Intelligence Tools

AI tools were used to assist with the initial structure and development of the Python implementation. The code was subsequently reviewed, tested and adapted as part of the independent research process.

AI assistance is acknowledged in accordance with the assessment requirements.

## 12. Academic Context

This repository contains the Python implementation developed as part of an academic research project investigating supervised machine learning and reinforcement learning approaches to student retention.

## 13. References

Mnih, V. et al. (2015) 'Human-level control through deep reinforcement learning', *Nature*, 518, pp. 529–533. Available at https://doi.org/10.1038/nature14236.

Sutton, R.S. and Barto, A.G. (2018) *Reinforcement Learning: An Introduction*. 2nd edn. Cambridge, MA: MIT Press. Available at http://incompleteideas.net/book/the-book-2nd.html.

Veda, U. (n.d.) *Student Dropout and Academic Success 12K*. Kaggle. Available at https://www.kaggle.com/datasets/vedauv/student-dropout-and-academic-success-12k.

## 14. Licence and Dataset Usage

This repository is provided for academic and educational purposes.

The dataset remains subject to its original Kaggle licence and terms of use. Users should consult the original dataset page before downloading, redistributing or reusing the data.