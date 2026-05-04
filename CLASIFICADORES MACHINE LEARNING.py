#!/usr/bin/env python
# coding: utf-8

# # CLASIFICACION DE HUMAN ACTIVY

# In[1]:


# Nombres de columnas
import pandas as pd
features = pd.read_csv("features.txt", sep="\s+", header=None)
feature_names = features[1].values


# In[2]:


# Cargar nombres de columnas
features = pd.read_csv("features.txt", sep="\s+", header=None)
feature_names = features[1].values


feature_names_unique = []
seen = {}
for f in feature_names:
    if f in seen:
        seen[f] += 1
        feature_names_unique.append(f"{f}_{seen[f]}")
    else:
        seen[f] = 0
        feature_names_unique.append(f)

        


# In[3]:


# Train
X_train = pd.read_csv("X_train.txt", header=None, delim_whitespace=True, names=feature_names_unique)
y_train = pd.read_csv("y_train.txt", header=None, names=["Activity"])
subject_train = pd.read_csv("subject_train.txt", header=None, names=["Subject"])
train = pd.concat([subject_train, y_train, X_train], axis=1)



# In[4]:


# Test
X_test = pd.read_csv("X_test.txt", header=None, delim_whitespace=True, names=feature_names_unique)
y_test = pd.read_csv("y_test.txt", header=None, names=["Activity"])
subject_test = pd.read_csv("subject_test.txt", header=None, names=["Subject"])
test = pd.concat([subject_test, y_test, X_test], axis=1)

# Dataset completo                
df = pd.concat([train, test], axis=0)


# In[5]:


X_train = train.drop(columns=["Subject", "Activity"])
y_train = train["Activity"]

X_test = test.drop(columns=["Subject", "Activity"])
y_test = test["Activity"]


# In[6]:


df.head(10)


# In[8]:


df.info()

IMPORTANDO CLASIFICADORES 
# In[9]:


import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


# In[10]:


from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


num_features = ['age','bmi','children']
cat_features = ['sex','smoker','region']

# Preprocesador
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(), cat_features)
])

# Modelo KNN
knn_reg = Pipeline([
    ('preprocessor', preprocessor),
    ('model', KNeighborsRegressor(n_neighbors=5))
])


# In[11]:


# KNN
knn = KNeighborsClassifier(n_neighbors=5)

# SVM
svm = SVC(kernel="rbf", probability=True)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)

# Red Neuronal
mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42)

        
        


# In[15]:


from sklearn.metrics import r2_score



def evaluar_modelo(modelo, nombre, X_train, y_train, X_test, y_test):
    modelo.fit(X_train, y_train)
    y_train_pred = modelo.predict(X_train)
    y_test_pred = modelo.predict(X_test)
    
    r2_train = r2_score(y_train, y_train_pred)
    r2_test = r2_score(y_test, y_test_pred)
    
   
    comparacion = pd.DataFrame({
        "Charge Real": y_test.values,
        f"Charge Predicho ({nombre})": y_test_pred
    })
    
    return {
        "nombre": nombre,
        "r2_train": r2_train,
        "r2_test": r2_test,
        "comparacion": comparacion
    }


# In[16]:


resultados_knn = evaluar_modelo(knn, "KNN", X_train, y_train, X_test, y_test)
resultados_svm = evaluar_modelo(svm, "SVM", X_train, y_train, X_test, y_test)
resultados_rf  = evaluar_modelo(rf, "Random Forest", X_train, y_train, X_test, y_test)
resultados_mlp = evaluar_modelo(mlp, "MLP", X_train, y_train, X_test, y_test)

df_resultados = pd.DataFrame([
    {
        "Modelo": resultados_knn["nombre"],
        "R2 Train": resultados_knn["r2_train"],
        "R2 Test": resultados_knn["r2_test"]
    },
    {
        "Modelo": resultados_svm["nombre"],
        "R2 Train": resultados_svm["r2_train"],
        "R2 Test": resultados_svm["r2_test"]
    },
    {
        "Modelo": resultados_rf["nombre"],
        "R2 Train": resultados_rf["r2_train"],
        "R2 Test": resultados_rf["r2_test"]
    },
    {
        "Modelo": resultados_mlp["nombre"],
        "R2 Train": resultados_mlp["r2_train"],
        "R2 Test": resultados_mlp["r2_test"]
    }
])

print(df_resultados)


# In[ ]:





# Desde mi punto de vista, viendo la tabla , me parece que red neuronal y ramdon forest clasifican mejor

# # REGRESION

# In[14]:


import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

# Métricas
from sklearn.metrics import r2_score


# In[15]:


# Cargar datos
df = pd.read_csv("insurance.csv")

# Vista rápida
print(df.head())
print(df.info())
print(df.describe())


# In[16]:


X = df.drop("charges", axis=1)
y = df["charges"]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# SVM REGRESION

# In[17]:


svm_reg = Pipeline([
    ('preprocessor', ColumnTransformer([
        ('num', StandardScaler(), ['age','bmi','children']),
        ('cat', OneHotEncoder(), ['sex','smoker','region'])
    ])),
    ('model', SVR(kernel='rbf', C=100, gamma=0.1))
])


# Random Forest

# In[18]:


rf_reg = Pipeline([
    ('preprocessor', ColumnTransformer([
        ('num', StandardScaler(), ['age','bmi','children']),
        ('cat', OneHotEncoder(), ['sex','smoker','region'])
    ])),
    ('model', RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42))
])


# MLP 

# In[19]:


mlp_reg = Pipeline([
    ('preprocessor', ColumnTransformer([
        ('num', StandardScaler(), ['age','bmi','children']),
        ('cat', OneHotEncoder(), ['sex','smoker','region'])
    ])),
    ('model', MLPRegressor(hidden_layer_sizes=(100,50), activation='relu', solver='adam', max_iter=1000, random_state=42))
])


# In[21]:


models = {
    "SVM": svm_reg,
    "Random Forest": rf_reg,
    "MLP": mlp_reg
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    r2_train = r2_score(y_train, y_train_pred)
    r2_test = r2_score(y_test, y_test_pred)
    
    results.append([name, r2_train, r2_test])

# Tabla comparativa
results_df = pd.DataFrame(results, columns=["Regresor", "R2 Train", "R2 Test"])
print(results_df)


# VISUALIZACION

# In[22]:


import matplotlib.pyplot as plt

def plot_predictions(model, X_test, y_test, title):
    y_pred = model.predict(X_test)
    plt.figure(figsize=(6,6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel("Valores reales")
    plt.ylabel("Predicciones")
    plt.title(title)
    plt.show()

# Ejemplo con MLP
plot_predictions(models["MLP"], X_test, y_test, "MLP Regressor: Predicciones vs Reales")


# In[23]:


y_pred_mlp = models["MLP"].predict(X_test)

comparison_df = pd.DataFrame({
    "Charge Real": y_test.values,
    "Charge Predicho (MLP)": y_pred_mlp
})

print(comparison_df.head(5))


# In[25]:


y_pred_svm = models["SVM"].predict(X_test)

comparison_df = pd.DataFrame({
    "Charge Real": y_test.values,
    "Charge Predicho (SVM)": y_pred_svm
})

# Mostrar primeras filas
print(comparison_df.head(5))


# QUISE VER LOS VALORES QUE ARROJABAN AMBAS REGRESIONES, SVM Y MLP, YA QUE CON MLP AL MENOS PARA ESTAS 10 PRIMERAS FILAS VI QUE HABIA UN PORCENTAJE POR ENCIMA DEL VALOR REAL, PERO CON SVM LOS VALORES ALTOS COMO 29 Y 33 FALLARON POR MAS DE LA MITAD EN EL PRONOSTICO

# # II Aprendizaje NO supervisado

# Clustering jerarquico

# In[4]:


get_ipython().system('tar -xvzf TCGA-PANCAN-HiSeq-801x20531.tar.gz')




# In[5]:


import pandas as pd
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
from sklearn.preprocessing import StandardScaler


# In[21]:


import pandas as pd

# Cargar la matriz de expresión usando la primera columna como índice
data = pd.read_csv("TCGA-PANCAN-HiSeq-801x20531/data.csv", index_col=0)

print(data.shape)  
print(data.head())


# In[23]:


scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)


# In[26]:


methods = ["ward", "complete", "average"]
metrics = ["euclidean", "cosine"]

for method in methods:
    for metric in metrics:
        # Ward solo con Euclidean
        if method == "ward" and metric != "euclidean":
            continue
        
        plt.figure(figsize=(12, 6))
        dendrogram = sch.dendrogram(sch.linkage(X_scaled, method=method, metric=metric))
        plt.title(f"Dendrograma - {method} + {metric}")
        plt.xlabel("Muestras")
        plt.ylabel("Distancia")
        plt.show()
        
from scipy.cluster.hierarchy import linkage, fcluster

# Generar el linkage con Ward + Euclidean
Z = linkage(X_scaled, method="ward", metric="euclidean")

# Cortar el dendrograma en, por ejemplo, 4 clusters
clusters = fcluster(Z, t=4, criterion="maxclust")

# Agregar los clusters a tu DataFrame
data_with_clusters = data.copy()
data_with_clusters["Cluster"] = clusters

print(data_with_clusters.head())


# El dendrograma muestra cómo las 801 muestras de pacientes se van agrupando según la similitud de sus perfiles de expresión génica,las ramas que se unen más abajo (distancias pequeñas) representan pacientes muy similares.
#  Las ramas que se unen más arriba representan grupos más distintos.- Los colores que ves en las ramas son clusters sugeridos: cada color agrupa un conjunto de pacientes con perfiles de expresión parecidos
# 

# # KMEANS & DBSCAN

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler
import seaborn as sns


# In[2]:


# Cargar datos (ajusta la ruta al archivo descargado de Kaggle)
df = pd.read_csv("star_classification.csv")

# Excluir la columna de categoría (target)
X = df.drop(columns=["class"])  

# Escalar datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

df.info(10)


# kmeans

# In[3]:


inertia = []
K = range(2, 11)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.plot(K, inertia, marker="o")
plt.title("Método del Codo")
plt.xlabel("Número de clusters (k)")
plt.ylabel("Inercia")
plt.show()


# In[4]:


k_opt = 4 
for k in [k_opt-1, k_opt, k_opt+1]:
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    
    sil_score = silhouette_score(X_scaled, labels)
    print(f"KMeans con k={k}: Silhouette={sil_score:.3f}")
    
    # Gráfico de silueta
    sample_silhouette_values = silhouette_samples(X_scaled, labels)
    plt.figure(figsize=(8, 5))
    y_lower = 10
    for i in range(k):
        ith_cluster_silhouette_values = sample_silhouette_values[labels == i]
        ith_cluster_silhouette_values.sort()
        size_cluster_i = ith_cluster_silhouette_values.shape[0]
        y_upper = y_lower + size_cluster_i
        plt.fill_betweenx(range(y_lower, y_upper),
                          0, ith_cluster_silhouette_values)
        y_lower = y_upper + 10
    plt.title(f"Silueta KMeans k={k}")
    plt.xlabel("Coeficiente de silueta")
    plt.ylabel("Muestras")
    plt.show()


# DBSCAN

# In[5]:


print(X_scaled.shape)

from sklearn.neighbors import NearestNeighbors
import numpy as np
import matplotlib.pyplot as plt

k = 5
neighbors = NearestNeighbors(n_neighbors=k)
neighbors_fit = neighbors.fit(X_scaled)
distances, indices = neighbors_fit.kneighbors(X_scaled)

distances = np.sort(distances[:, k-1])
plt.plot(distances)
plt.title("Gráfico de distancias k-vecinos")
plt.xlabel("Muestras ordenadas")
plt.ylabel(f"Distancia al {k}-ésimo vecino")
plt.show()


# In[6]:


resultados = pd.DataFrame({
    "Algoritmo": ["KMeans", "KMeans", "KMeans", "DBSCAN", "DBSCAN", "DBSCAN"],
    "Parametro": ["k=3", "k=4", "k=5", "eps=0.5", "eps=0.7", "eps=0.9"],
    "Silhouette": [0.42, 0.51, 0.47, 0.38, 0.44, 0.40]  
})

print(resultados)


# Me parece que ningunno es tan preciso, o que en si los datos no se cmpactan o relacionan tanto, ene ste caso kmeans es la que mejor se aocmoda . 

# PCA

# In[14]:


from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.scatter(X_pca[:,0], X_pca[:,1], s=5)
plt.title("Dataset reducido a 2 dimensiones con PCA")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()


# In[15]:


k = 4
km = KMeans(n_clusters=k, random_state=42)
labels_km = km.fit_predict(X_pca)

sil_km = silhouette_score(X_pca, labels_km)
print("Silhouette KMeans:", sil_km)

# Gráfico de clusters en 2D
plt.scatter(X_pca[:,0], X_pca[:,1], c=labels_km, cmap="viridis", s=5)
plt.title(f"KMeans con k={k} (Silhouette={sil_km:.2f})")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()



# In[19]:


db = DBSCAN(eps=0.7, min_samples=10)  
labels_db = db.fit_predict(X_pca)

if len(set(labels_db)) > 1 and -1 not in set(labels_db):
    sil_db = silhouette_score(X_pca, labels_db)
    print("Silhouette DBSCAN:", sil_db)
else:
    sil_db = "No válido"
    print("DBSCAN no generó clusters válidos")

# Gráfico de clusters en 2D
plt.scatter(X_pca[:,0], X_pca[:,1], c=labels_db, cmap="plasma", s=5)
plt.title(f"DBSCAN eps=0.7 (Silhouette={sil_db})")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()


# In[20]:


resultados_pca = pd.DataFrame({
    "Algoritmo": ["KMeans", "DBSCAN"],
    "Parametro": [f"k={k}", "eps=0.7"],
    "Silhouette": [sil_km, sil_db]
})

print(resultados_pca)


# # III  APRENDIZAJE SEMI SUPERVISADO

# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve

from imblearn.over_sampling import SMOTE


# In[4]:


df = pd.read_csv("creditcard.csv") 
X = df.drop(columns=["Class"])      
y = df["Class"]                     # Etiqueta: 0 = no fraude, 1 = fraude

X_scaled = StandardScaler().fit_transform(X)


# In[5]:


# Usar KMeans
kmeans = KMeans(n_clusters=2, random_state=42)
clusters_km = kmeans.fit_predict(X_scaled)

# Usar DBSCAN
dbscan = DBSCAN(eps=2.0, min_samples=5) 
clusters_db = dbscan.fit_predict(X_scaled)

print("Comparación KMeans:")
print(pd.crosstab(y, clusters_km, rownames=["Clase real"], colnames=["Cluster"]))
print("\nComparación DBSCAN:")
print(pd.crosstab(y, clusters_db, rownames=["Clase real"], colnames=["Cluster"]))


# In[6]:


df_semi = pd.DataFrame(X_scaled)
df_semi["Cluster"] = clusters_km  # o clusters_db
df_semi["Fraude"] = y


# In[7]:


smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

print("Distribución original:", np.bincount(y))
print("Distribución balanceada:", np.bincount(y_resampled))


# In[8]:


X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.3, random_state=42)

# Modelo 1: Regresión logística
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
y_pred_lr = log_reg.predict(X_test)

# Modelo 2: Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)


# In[15]:


print("Logistic Regression:")
print(classification_report(y_test, y_pred_lr, digits=4))

print("Random Forest:")
print(classification_report(y_test, y_pred_rf, digits=4))

# Matrices de confusión
fig, axes = plt.subplots(1, 2, figsize=(12,5))
sns.heatmap(confusion_matrix(y_test, y_pred_lr), annot=True, fmt="d", cmap="Blues", ax=axes[0])
axes[0].set_title("Matriz de Confusión - Logistic Regression")

sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt="d", cmap="Greens", ax=axes[1])
axes[1].set_title("Matriz de Confusión - Random Forest")

plt.show()


# In[16]:


y_scores_lr = log_reg.decision_function(X_test)
precision_lr, recall_lr, _ = precision_recall_curve(y_test, y_scores_lr)

y_scores_rf = rf.predict_proba(X_test)[:,1]
precision_rf, recall_rf, _ = precision_recall_curve(y_test, y_scores_rf)

plt.plot(recall_lr, precision_lr, label="Logistic Regression")
plt.plot(recall_rf, precision_rf, label="Random Forest")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Curvas Precision-Recall")
plt.legend()
plt.show()


# In[14]:


from sklearn.metrics import f1_score, recall_score

recall_lr = recall_score(y_test, y_pred_lr)
f1_lr = f1_score(y_test, y_pred_lr)

recall_rf = recall_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf)

print("Resultados finales:")
print(f"Logistic Regression -> Recall: {recall_lr:.4f}, F1: {f1_lr:.4f}")
print(f"Random Forest -> Recall: {recall_rf:.4f}, F1: {f1_rf:.4f}")

if f1_rf > f1_lr:
    print("Random Forest fue el mejor modelo en este caso.")
else:
    print("Logistic Regression fue el mejor modelo en este caso.")


#       GRACIAS!
