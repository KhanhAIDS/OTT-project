import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

def get_feature_columns(df):
    prefixes = ['FlowCount_', 'MeanDuration_', 'AvgPacketSize_', 'AvgBytesPerSec_']
    return [col for col in df.columns if any(col.startswith(prefix) for prefix in prefixes)]

def plot_label_distribution(df, dataset_name, ax):
    if 'Cluster' in df.columns:
        label_col = 'Cluster'
    elif 'UserGroup' in df.columns:
        label_col = 'UserGroup'
    else:
        return
    
    label_counts = df[label_col].value_counts(normalize=True) * 100
    label_counts = label_counts.sort_index()
    
    bars = ax.bar(label_counts.index.astype(str), label_counts.values)
    ax.set_title(f'Label Distribution - {dataset_name}')
    ax.set_xlabel('Label')
    ax.set_ylabel('Percentage (%)')
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom')

def compute_clustering_score(dataset_file):
    df = pd.read_csv(dataset_file)
    print(f"\nProcessing dataset: {dataset_file}")
    
    feature_cols = get_feature_columns(df)
    if not feature_cols:
        print("No numeric feature columns matching the metric prefixes were found.")
        return None
    
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])
    
    if 'Cluster' in df.columns:
        labels = df['Cluster']
    elif 'UserGroup' in df.columns:
        labels = df['UserGroup'].astype('category').cat.codes
    else:
        print("No clustering labels (Cluster/UserGroup) found in the dataset.")
        return None
    
    score = silhouette_score(X, labels)
    return score, df

def main():
    datasets = ["user_groups_dataset.csv", "user_groups_dataset_2.csv"]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Target Label Distribution in Percentage')
    
    for i, dataset in enumerate(datasets):
        result = compute_clustering_score(dataset)
        if result is not None:
            score, df = result
            print(f"Silhouette Score for {dataset}: {score:.4f}")
            
            plot_label_distribution(df, dataset, axes[i])
    
    plt.tight_layout()
    plt.savefig('label_distribution.png')
    plt.show()

if __name__ == "__main__":
    main()