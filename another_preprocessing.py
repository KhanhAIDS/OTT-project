import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate
import os
import matplotlib.pyplot as plt

os.environ['OMP_NUM_THREADS'] = '5'

def process_dataset_to_user_groups(input_file, output_file):
    
    print("Loading and filtering data...")
    df = pd.read_csv(input_file)
    
    df = df[df['Source.IP'].str.startswith('192.168.')]
    
    ott_apps = [
        'GOOGLE_MAPS', 'GOOGLE', 'GMAIL', 'FACEBOOK', 'EBAY', 
        'DROPPOOK', 'DEEPER', 'APPLE_ICLOUD', 'APPLE', 
        'AMAZON', 'SPOTIFY', 'SKYPE', 'NETFLIX', 'MSN', 'MS_ONE_DRIVE', 
        'LASTFM', 'INSTAGRAM', 'YAHOO', 'WIKIPEDIA', 'WHATSAPP', 
        'WAZE', 'TWITTER', 'TWITCH', 'TEAMSPEAK', 'YOUTUBE'
    ]
    df['ProtocolName'] = df['ProtocolName'].str.upper()
    df = df[df['ProtocolName'].isin(ott_apps)]
    
    print("Calculating metrics per user per application...")
    grouped = df.groupby(['Source.IP', 'ProtocolName'])
    user_app_stats = grouped.agg({
        'Flow.ID': 'count',
        'Flow.Duration': 'mean',
        'Average.Packet.Size': 'mean',
        'Flow.Bytes.s': 'mean'
    }).reset_index()
    
    print("Creating user-level dataset...")
    metrics = ['FlowCount', 'MeanDuration', 'AvgPacketSize', 'AvgBytesPerSec']
    pivoted = []
    for metric, col in zip(metrics, ['Flow.ID', 'Flow.Duration', 'Average.Packet.Size', 'Flow.Bytes.s']):
        pivot = user_app_stats.pivot(
            index='Source.IP', columns='ProtocolName', values=col
        ).add_prefix(f'{metric}_').fillna(0)
        pivoted.append(pivot)
    user_stats = pd.concat(pivoted, axis=1)
    
    user_stats['TotalFlows'] = user_stats[[c for c in user_stats.columns if c.startswith('FlowCount_')]].sum(axis=1)
    
    print("Performing clustering with weighted features...")
    feature_cols = [c for c in user_stats.columns 
                    if any(c.startswith(prefix) for prefix in ['FlowCount_', 'MeanDuration_', 'AvgPacketSize_', 'AvgBytesPerSec_'])]
    scaler = StandardScaler()
    features = scaler.fit_transform(user_stats[feature_cols])
    
    metric_weights = {
        'FlowCount_': 0.20,
        'MeanDuration_': 0.30,
        'AvgPacketSize_': 0.10,
        'AvgBytesPerSec_': 0.40
    }
    app_weights = {
        'NETFLIX': 0.14,
        'YOUTUBE': 0.13,
        'TWITCH': 0.09,
        'INSTAGRAM': 0.06,
        'FACEBOOK': 0.06,
        'SPOTIFY': 0.05,
        'WHATSAPP': 0.04,
        'SKYPE': 0.04,
        'TWITTER': 0.03,
        'GMAIL': 0.03,
        'TEAMSPEAK': 0.02,
        'GOOGLE_MAPS': 0.02,
        'GOOGLE': 0.02,
        'APPLE': 0.02,
        'APPLE_ICLOUD': 0.02,
        'AMAZON': 0.02,
        'MS_ONE_DRIVE': 0.01,
        'EBAY': 0.01,
        'WAZE': 0.01,
        'YAHOO': 0.01,
        'MSN': 0.01,
        'WIKIPEDIA': 0.01,
        'LASTFM': 0.01
    }
    
    weight_vector = []
    for col in feature_cols:
        for metric_prefix in metric_weights.keys():
            if col.startswith(metric_prefix):
                app = col[len(metric_prefix):]
                app_wt = app_weights.get(app, 1)
                weight = metric_weights[metric_prefix] * app_wt
                weight_vector.append(weight)
                break
    weight_vector = np.array(weight_vector)
    
    weighted_features = features * weight_vector
    
    kmeans = KMeans(
        n_clusters=3,
        init='random',
        n_init=10,
        max_iter=100,
        random_state=42
    )
    user_stats['Cluster'] = kmeans.fit_predict(weighted_features)
    
    def weighted_flow_sum(row):
        s = 0.0
        for col in row.index:
            if col.startswith('FlowCount_'):
                app = col[len('FlowCount_'):]
                wt = metric_weights['FlowCount_'] * app_weights.get(app, 1)
                s += row[col] * wt
        return s
    user_stats['WeightedTotalFlows'] = user_stats.apply(weighted_flow_sum, axis=1)
    
    cluster_means = user_stats.groupby('Cluster')['WeightedTotalFlows'].mean()
    sorted_clusters = cluster_means.sort_values().index.tolist()
    label_map = {
        sorted_clusters[0]: 'Low Consumption',
        sorted_clusters[1]: 'Medium Consumption',
        sorted_clusters[2]: 'High Consumption'
    }
    user_stats['UserGroup'] = user_stats['Cluster'].map(label_map)
    
    analyze_feature_importance(weighted_features, feature_cols, kmeans)
    
    print("\n=== FINAL RESULTS ===")
    generate_analysis_report(user_stats)
    
    user_stats.to_csv(output_file, index=False)
    print(f"\nDataset saved to {output_file}")

def analyze_feature_importance(feature_cols, kmeans):

    centers = kmeans.cluster_centers_
    feat_importance = np.std(centers, axis=0)
    df_feat_imp = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': feat_importance
    })
    df_feat_imp.sort_values(by='Importance', ascending=False, inplace=True)
    print("\n[Feature Impact] Attributes affecting clustering the most:")
    print(tabulate(df_feat_imp, headers='keys', tablefmt='grid', floatfmt=".4f"))

def generate_analysis_report(user_stats):
    
    print(f"\n[1] Dataset Composition")
    print(f"- Total users: {len(user_stats):,}")
    print(f"- Total attributes: {len(user_stats.columns)}")
    print(f"- Time period: April-May 2017 (6 days)")
    
    cluster_dist = user_stats['UserGroup'].value_counts()
    print("\n[2] Cluster Distribution")
    print(tabulate({
        'User Group': cluster_dist.index,
        'Count': cluster_dist.values,
        'Percentage': (cluster_dist / len(user_stats) * 100).round(1)
    }, headers='keys', tablefmt='grid'))
    
    print("\n[3] Top Applications by Consumption Group")
    app_metrics = ['FlowCount', 'MeanDuration', 'AvgPacketSize', 'AvgBytesPerSec']
    for group in ['Low Consumption', 'Medium Consumption', 'High Consumption']:
        group_data = user_stats[user_stats['UserGroup'] == group]
        print(f"\n{group} Consumption Users:")
        top_apps = group_data[[c for c in group_data.columns if c.startswith('FlowCount_')]].mean().nlargest(5)
        app_table = []
        for app, flows in top_apps.items():
            app_name = app.replace('FlowCount_', '')
            row = {'Application': app_name, 'Avg Flows': f"{flows:.1f}"}
            for metric in app_metrics:
                val = group_data[f"{metric}_{app_name}"].mean()
                if metric == 'MeanDuration':
                    row[metric] = f"{val:.1f} ms"
                elif metric == 'AvgPacketSize':
                    row[metric] = f"{val:.1f} bytes"
                elif metric == 'AvgBytesPerSec':
                    row[metric] = f"{val:.1f} B/s"
                else:
                    row[metric] = f"{val:.1f}"
            app_table.append(row)
        print(tabulate(app_table, headers='keys', tablefmt='grid'))
    
    print("\n[4] Comprehensive Statistics for Key Attributes")
    stats_cols = (
        [f"FlowCount_{app}" for app in ['GOOGLE', 'YOUTUBE', 'FACEBOOK']] +
        ['TotalFlows']
    )
    full_stats = user_stats[stats_cols].describe(percentiles=[.25, .5, .75]).transpose()
    full_stats['zeros%'] = ((user_stats[stats_cols] == 0).mean() * 100).round(1)
    print(tabulate(full_stats[['mean', 'std', 'min', '25%', '50%', '75%', 'max', 'zeros%']],
                   headers=['Metric', 'Mean', 'Std', 'Min', '25%', 'Median', '75%', 'Max', 'Zeros%'],
                   tablefmt='grid', floatfmt=".1f"))

if __name__ == "__main__":
    process_dataset_to_user_groups(
        input_file="dataset.csv",
        output_file="user_groups_dataset_2.csv"
    )