import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             v_measure_score, silhouette_score)

# ---------- 1. Загрузка данных ----------
X = np.loadtxt('UCI HAR Dataset/train/X_train.txt')          # 561 признак
y = np.loadtxt('UCI HAR Dataset/train/y_train.txt').astype(int)  # 1..6
activity_names = {1:'WALKING', 2:'WALKING_UPSTAIRS', 3:'WALKING_DOWNSTAIRS',
                  4:'SITTING', 5:'STANDING', 6:'LAYING'}

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------- 2. Разные способы снижения размерности ----------
embeddings = {}

# PCA: 2 компоненты — для картинок, 50 — для кластеризации
pca2 = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
pca50 = PCA(n_components=50, random_state=42).fit_transform(X_scaled)
embeddings['PCA-2'] = pca2
embeddings['PCA-50'] = pca50

# t-SNE (работает по PCA-50 — так быстрее и стабильнее)
tsne = TSNE(n_components=2, perplexity=30, random_state=42,
            init='pca').fit_transform(pca50)
embeddings['t-SNE'] = tsne

# UMAP — если установлен (pip install umap-learn)
try:
    import umap
    umap_emb = umap.UMAP(n_components=2, n_neighbors=30,
                         min_dist=0.1, random_state=42).fit_transform(X_scaled)
    embeddings['UMAP'] = umap_emb
except ImportError:
    print('umap-learn не установлен — пропускаю')

# ---------- 3. Кластеризация (истинных классов 6, k=6) ----------
clustering_results = {}

for name, emb in embeddings.items():
    km = KMeans(n_clusters=6, n_init=20, random_state=42).fit_predict(emb)
    clustering_results[name] = km
    # также кластеризуем PCA-50 алгоритмами, которые не требуют 2D
    if name == 'PCA-50':
        clustering_results['KMeans on scaled (без PCA)'] = \
            KMeans(n_clusters=6, n_init=20, random_state=42).fit_predict(X_scaled)
        clustering_results['Agglomerative (Ward) on PCA-50'] = \
            AgglomerativeClustering(n_clusters=6, linkage='ward').fit_predict(emb)

# ---------- 4. Визуализация ----------
fig, axes = plt.subplots(2, 2, figsize=(16, 13))
for ax, (name, emb) in zip(axes.flat, [('PCA-2', pca2), ('t-SNE', tsne)] + 
                              [(k, embeddings[k]) for k in embeddings 
                               if k not in ('PCA-2', 't-SNE')][:2]):
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap='tab10', s=8, alpha=0.7)
    ax.set_title(f'{name}: окрашено ИСТИННЫМИ метками', fontsize=13)
fig.suptitle('Проекции HAR: истинные классы', fontsize=16)
plt.tight_layout(); plt.savefig('har_true.png', dpi=150); plt.show()

fig, axes = plt.subplots(2, 2, figsize=(16, 13))
for ax, (name, labels) in zip(axes.flat, list(clustering_results.items())[:4]):
    emb = embeddings.get(name, pca50)
    ax.scatter(emb[:, 0], emb[:, 1], c=labels, cmap='tab10', s=8, alpha=0.7)
    ax.set_title(f'{name}: кластеры KMeans')
fig.suptitle('Проекции HAR: результат кластеризации', fontsize=16)
plt.tight_layout(); plt.savefig('har_clusters.png', dpi=150); plt.show()

# Сопоставление кластеров с классами
ct = pd.crosstab(clustering_results['PCA-50'], y)
ct.columns = [activity_names[c] for c in ct.columns]
print(ct)
sns.heatmap(ct, annot=True, fmt='d', cmap='Blues')
plt.title('Кластеры × истинные виды активности'); plt.show()

def evaluate(name, labels):
    return {
        'Метод': name,
        'ARI': adjusted_rand_score(y, labels),
        'NMI': normalized_mutual_info_score(y, labels),
        'V-measure': v_measure_score(y, labels),
        'Silhouette': silhouette_score(
            X_scaled[:2000] if len(X_scaled) > 5000 else X_scaled, labels[:2000])
    }

results = pd.DataFrame([evaluate(n, l) for n, l in clustering_results.items()])
print(results.sort_values('ARI', ascending=False).round(3))

records = []

for n_comp in [10, 20, 30, 50, 100]:
    emb = PCA(n_components=n_comp, random_state=42).fit_transform(X_scaled)

    for k in [5, 6, 7]:
        km = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(emb)
        records.append({'reducer': f'PCA-{n_comp}', 'algo': f'KMeans k={k}',
                        'ARI': adjusted_rand_score(y, km),
                        'NMI': normalized_mutual_info_score(y, km),
                        'Silhouette': silhouette_score(emb, km)})

    agg = AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(emb)
    records.append({'reducer': f'PCA-{n_comp}', 'algo': f'Ward k={k}',
                    'ARI': adjusted_rand_score(y, agg),
                    'NMI': normalized_mutual_info_score(y, agg),
                    'Silhouette': silhouette_score(emb, agg)})

# t-SNE и UMAP с разными параметрами
for perp in [30, 50, 100]:
    tsne = TSNE(n_components=2, perplexity=perp, random_state=42).fit_transform(pca50)
    km = KMeans(n_clusters=6, n_init=20, random_state=42).fit_predict(tsne)
    records.append({'reducer': f't-SNE perp={perp}', 'algo': 'KMeans k=6',
                    'ARI': adjusted_rand_score(y, km),
                    'NMI': normalized_mutual_info_score(y, km),
                    'Silhouette': silhouette_score(tsne, km)})

df = pd.DataFrame(records).sort_values('ARI', ascending=False)
print(df.round(3).to_string(index=False))
print('\nЛучший вариант:', df.iloc[0].to_dict())
