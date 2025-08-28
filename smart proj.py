import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

df = pd.read_excel(r"C:\Users\Lenovo\Downloads\customer_churn_dataset.xlsx")

df.drop(columns=['customerID'], inplace=True)

le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])
X = df.drop('Churn', axis=1)
y = df['Churn']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

def evaluate_fitness(individual, X, y, model):
    if np.count_nonzero(individual) == 0:
        return 0
    X_selected = X[:, individual == 1]
    scores = cross_val_score(model, X_selected, y, cv=5, scoring='f1')
    return scores.mean()

def initial_population(n_individuals, n_features):
    return np.random.randint(2, size=(n_individuals, n_features))

def select_parents(population, fitnesses):
    idx = np.argsort(fitnesses)[-2:]
    return population[idx]

def crossover(parent1, parent2):
    point = np.random.randint(1, len(parent1) - 1)
    child1 = np.concatenate([parent1[:point], parent2[point:]])
    child2 = np.concatenate([parent2[:point], parent1[point:]])
    return child1, child2

def mutate(individual, mutation_rate=0.1):
    for i in range(len(individual)):
        if random.random() < mutation_rate:
            individual[i] = 1 - individual[i]
    return individual

def genetic_algorithm(X, y, model, max_generations=100, population_size=8, min_improvement=1e-4):
    n_features = X.shape[1]
    population = initial_population(population_size, n_features)
    fitness_history = []

    best_overall = None
    best_f1_overall = 0

    previous_best_f1 = None
    no_change_count = 0

    for gen in range(max_generations):
        fitnesses = np.array([evaluate_fitness(ind, X, y, model) for ind in population])
        best_f1 = fitnesses.max()
        fitness_history.append(best_f1)
        print(f"Generation {gen}, Best F1: {best_f1:.4f}")

        gen_best_idx = np.argmax(fitnesses)

        # Update overall best
        if best_f1 > best_f1_overall + min_improvement:
            best_f1_overall = best_f1
            best_overall = population[gen_best_idx].copy()

        # Early stopping logic
        if previous_best_f1 is not None:
            if best_f1 < previous_best_f1:
                print("\nEarly stopping: F1 score decreased.")
                break
            elif best_f1 == previous_best_f1:
                no_change_count += 1
                if no_change_count >= 3:
                    print("\nEarly stopping: F1 score did not improve for 2 consecutive generations.")
                    break
            else:
                no_change_count = 0
        previous_best_f1 = best_f1

        new_population = []
        parents = select_parents(population, fitnesses)
        while len(new_population) < population_size:
            child1, child2 = crossover(*parents)
            new_population.append(mutate(child1.copy()))
            new_population.append(mutate(child2.copy()))
        population = np.array(new_population[:population_size])  # Ensure exact size

    plt.plot(fitness_history, marker='o')
    plt.xlabel("Generation")
    plt.ylabel("Best F1 Score")
    plt.title("Genetic Algorithm Progress")
    plt.grid()
    plt.tight_layout()
    plt.show()

    return best_overall


model = RandomForestClassifier(random_state=42)
best_features_mask = genetic_algorithm(X_scaled, y, model)

X_selected = X_scaled[:, best_features_mask == 1]
X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

selected_feature_names = np.array(X.columns)[best_features_mask == 1]
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n--- Final Evaluation ---")
print("Selected Features:", selected_feature_names)
print("Accuracy:", accuracy)
print("F1 Score:", f1)

np.save("best_feature_mask.npy", best_features_mask)
with open("ga_results.txt", "w") as f:
    f.write("Selected Features:\n")
    f.write(", ".join(selected_feature_names))
    f.write(f"\n\nAccuracy: {accuracy:.4f}\nF1 Score: {f1:.4f}")

cm = confusion_matrix(y_test, y_pred)
labels = ['No Churn', 'Churn']

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(6, 5))
sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Greens', xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Normalized Confusion Matrix")
plt.tight_layout()
plt.show()

importances = model.feature_importances_
selected_indices = np.where(best_features_mask == 1)[0]
selected_features = np.array(X.columns)[selected_indices]
selected_importances = importances

sorted_idx = np.argsort(selected_importances)
plt.figure(figsize=(10, 6))
plt.barh(range(len(selected_importances)), selected_importances[sorted_idx], color='skyblue')
plt.yticks(range(len(selected_importances)), selected_features[sorted_idx])
plt.xlabel("Feature Importance")
plt.title("Feature Importances of Selected Features (Random Forest)")
plt.tight_layout()
plt.show()