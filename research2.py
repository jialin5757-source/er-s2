# --------------------------------------------------
# Unified top imports (remove duplicates, keep all required libraries without omission)
# --------------------------------------------------
from __future__ import print_function
import pandas as pd
import numpy as np
import time
import os
import webbrowser
import warnings
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import plotly.express as px
import plotly.io as pio
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots

from ydata_profiling import ProfileReport
from yellowbrick.classifier import ClassPredictionError
from tqdm import trange, tqdm

from scipy.stats import gmean, gstd, describe
from scipy.stats.mstats import winsorize

from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs
from sklearn.metrics import (
    roc_curve, roc_auc_score, precision_score, f1_score, RocCurveDisplay,
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
    accuracy_score, recall_score
)
from sklearn.model_selection import (
    train_test_split, GridSearchCV, ShuffleSplit, LearningCurveDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier, BaggingClassifier, AdaBoostClassifier, VotingClassifier
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# --------------------------------------------------
# Global configuration
# --------------------------------------------------
warnings.filterwarnings("ignore")
pio.templates.default = "plotly_dark"
FILE_PATH = "/Users/pro/Jia/durham project date/creditcard.csv"
FEATHER_PATH = "/Users/pro/Jia/durham project date/creditcard.feather"
REPORT_PATH = "/Users/pro/Jia/durham project date/creditcard_report.html"
DATA_REGION = "Europe"
DATA_TIME_RANGE = "2023-2026"


# --------------------------------------------------
# Core functions
# --------------------------------------------------
def pandas_title(data, title="Data Description"):
    """Unified display function (fix Styler compatibility error)"""
    print(f"\n===== {title} =====")
    if hasattr(data, 'data') and type(data).__name__ == 'Styler':
        data = data.data  # Extract original DataFrame from Styler
    if isinstance(data, pd.DataFrame):
        print(data.round(4))
    else:
        print(data)
    if "Duplicate Value Statistics" in title:
        print("\n📌 Note: False = Unique row count, True = Duplicate row count")


def reduce_memory_usage(df, verbose=True):
    """Memory optimization function"""
    numerics = ["int8", "int16", "int32", "int64", "float16", "float32", "float64"]
    start_mem = df.memory_usage(deep=True).sum() / (1024 ** 2)

    for col in df.columns:
        col_type = df[col].dtype
        if col_type in numerics:
            c_min, c_max = df[col].min(), df[col].max()
            if str(col_type)[:3] == "int":
                if c_min >= np.iinfo(np.int8).min and c_max <= np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min >= np.iinfo(np.int16).min and c_max <= np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min >= np.iinfo(np.int32).min and c_max <= np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min >= np.finfo(np.float16).min and c_max <= np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min >= np.finfo(np.float32).min and c_max <= np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)

    end_mem = df.memory_usage(deep=True).sum() / (1024 ** 2)
    if verbose:
        reduction_percent = 100 * (start_mem - end_mem) / start_mem
        print(f"✅ Memory optimized: {start_mem:.2f} MB → {end_mem:.2f} MB (Reduction: {reduction_percent:.1f}%)")
    return df


def calculate_memory_usage(df, name="Dataset"):
    """Calculate memory usage"""
    memory_usage = df.memory_usage(deep=True) / (1024 ** 2)
    memory_usage.loc['total'] = memory_usage.sum()
    memory_df = memory_usage.to_frame(name=f"{name} Memory Usage (MB)")
    memory_df = memory_df.reset_index().rename(columns={"index": "Column Name"})
    return memory_df


def plot_memory_usage(memory_df):
    """Plot memory usage (fix hard-coded column name issue)"""
    # Dynamically get memory usage column name (find column containing "Memory Usage (MB)")
    memory_col = [col for col in memory_df.columns if "Memory Usage (MB)" in col][0]

    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(
        y=memory_df["Column Name"],
        width=memory_df[memory_col],  # Use dynamically obtained column name
        color='#ee1f5f',
        edgecolor='black',
        alpha=0.8
    )
    ax.set_title(f"{DATA_REGION} {DATA_TIME_RANGE} Credit Card Dataset - Feature Memory Usage Analysis", fontsize=16, pad=20)
    ax.set_xlabel("Memory Usage (MB)", fontsize=12, labelpad=10)
    ax.set_ylabel("Column Name", fontsize=12, labelpad=10)
    for bar in bars:
        width = bar.get_width()
        ax.text(
            x=width + 0.0001,
            y=bar.get_y() + bar.get_height() / 2,
            s=f"{width:.6f} MB",
            va='center',
            ha='left',
            fontsize=10
        )
    ax.set_xlim(right=memory_df[memory_col].max() * 1.15)  # Use dynamically obtained column name
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.show()


def plot_memory_comparison(memory_df):
    """Plot memory comparison"""
    fig, ax = plt.subplots(figsize=(14, 10))
    columns = memory_df["Column Name"]
    original = memory_df["Original Memory Usage (MB)"]
    optimized = memory_df["Optimized Memory Usage (MB)"]
    y = np.arange(len(columns))
    width = 0.35

    bars1 = ax.barh(y - width / 2, original, width, label='Original', color='#ee1f5f', alpha=0.8)
    bars2 = ax.barh(y + width / 2, optimized, width, label='Optimized', color='#25d8b6', alpha=0.8)

    ax.set_title(f"{DATA_REGION} {DATA_TIME_RANGE} Credit Card Dataset - Memory Usage (Original vs Optimized)", fontsize=16, pad=20)
    ax.set_xlabel("Memory Usage (MB)", fontsize=12)
    ax.set_ylabel("Column Name", fontsize=12)
    ax.set_yticks(y)
    ax.set_yticklabels(columns)
    ax.legend()
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bar in bars1:
        ax.text(bar.get_width() + 0.0001, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.2f} MB", va='center', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_width() + 0.0001, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.2f} MB", va='center', fontsize=8)
    plt.tight_layout()
    plt.show()


def get_info_as_dataframe(df):
    """Extract data information"""
    columns = df.columns.tolist()
    info_dict = {
        "Column Name": columns,
        "Data Type": df.dtypes.astype(str).tolist(),
        "Non-Null Count": df.notnull().sum().tolist()
    }
    memory_mb = df.memory_usage(deep=True, index=False) / (1024 ** 2)
    info_dict["Memory Usage (MB)"] = memory_mb.tolist()
    info_df = pd.DataFrame(info_dict)
    total_row = {
        "Column Name": "Total",
        "Data Type": "-",
        "Non-Null Count": "-",
        "Memory Usage (MB)": info_df["Memory Usage (MB)"].sum()
    }
    info_df = pd.concat([info_df, pd.DataFrame([total_row])], ignore_index=True)
    return info_df


def matrix_confusion_plotly(cm, name):
    """Confusion matrix visualization"""
    font_settings = {'family': 'verdana', 'size': 16, 'color': 'white'}
    x_matrix = ['False', 'True']
    y_matrix = ['True', 'False']
    z_text = [['TN', 'FP'], ['FN', 'TP']]
    hover_text = [['True Neg', 'False Pos'], ['False Neg', 'True Pos']]

    hover = []
    for i in range(len(z_text)):
        hover.append([
            f"{h}<br>Quantity prediction: {val}<br>Percentage: {round(val / np.sum(cm) * 100, 2)}%"
            for h, val in zip(hover_text[i], cm[i])
        ])

    fig = ff.create_annotated_heatmap(
        cm[::-1],
        x=x_matrix,
        y=y_matrix,
        annotation_text=z_text[::-1],
        text=hover[::-1],
        hoverinfo='text',
        colorscale=px.colors.diverging.RdBu[::-1],
        showscale=True
    )
    fig.update_layout(
        title_text=f'<i><b>Confusion matrix for {name} ({DATA_TIME_RANGE})</b></i>',
        width=600,
        height=600,
        font=font_settings
    )
    fig.add_annotation(dict(
        font=dict(color="white", size=14),
        x=0.5, y=-0.12,
        showarrow=False,
        text="Predicted value",
        xref="paper", yref="paper"
    ))
    fig.add_annotation(dict(
        font=dict(color="white", size=14),
        x=-0.12, y=0.5,
        showarrow=False,
        text="Real value",
        textangle=-90,
        xref="paper", yref="paper"
    ))
    fig.show()


def RocCurves_plotly(models, X_te, y_te):
    """ROC curve visualization"""
    fig = go.Figure()
    fig.add_shape(
        type='line', line=dict(dash='dash', color='white'),
        x0=0, x1=1, y0=0, y1=1
    )

    for name, model in models.items():
        y_score = model.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, y_score)
        auc_score = roc_auc_score(y_te, y_score)
        label = f"{name} (AUC={auc_score:.2f})"
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=label, mode='lines'))

    fig.update_layout(
        title=f"{DATA_REGION} {DATA_TIME_RANGE} ROC Curves for Best Classifiers",
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        yaxis=dict(scaleanchor="x", scaleratio=1),
        xaxis=dict(constrain='domain'),
        width=800,
        height=700
    )
    fig.show()


# --------------------------------------------------
# Main execution logic (load dataset only once, remove duplicates, keep all display/visualization logic)
# --------------------------------------------------
if __name__ == "__main__":
    # Step 1: Sample code
    print("All libraries imported successfully!")
    X_sample, y_sample = make_blobs(n_samples=100, centers=2, n_features=2, random_state=42)
    df_sample = pd.DataFrame(X_sample, columns=["Feature1", "Feature2"])
    df_sample["Target"] = y_sample
    print(df_sample.head())

    X_train_sample, X_test_sample, y_train_sample, y_test_sample = train_test_split(
        df_sample[["Feature1", "Feature2"]], df_sample["Target"], test_size=0.2, random_state=42
    )
    clf = LogisticRegression()
    clf.fit(X_train_sample, y_train_sample)
    y_pred_sample = clf.predict(X_test_sample)
    print("Sample Classifier Accuracy:", accuracy_score(y_test_sample, y_pred_sample))

    plt.scatter(df_sample["Feature1"], df_sample["Feature2"], c=df_sample["Target"], cmap="coolwarm")
    plt.title("Sample Data Visualization")
    plt.show()


    # Step 2: Read CSV and convert to Feather
    def process_creditcard_data():
        if not os.path.exists(FILE_PATH):
            print(f"❌ Error: CSV file not found! Path: {FILE_PATH}")
            return
        print("📌 Starting to read CSV file...")
        start_csv = time.time()
        try:
            df_data = pd.read_csv(FILE_PATH)
        except Exception as e:
            print(f"❌ Failed to read CSV: {e}")
            return
        end_csv = time.time()
        print(f"✅ CSV reading completed! Time taken: {round(end_csv - start_csv, 3)} seconds")

        print("\n📌 Starting to save Feather file...")
        start_feather_save = time.time()
        df_data.to_feather(FEATHER_PATH)
        end_feather_save = time.time()
        print(f"✅ Feather saving completed! Time taken: {round(end_feather_save - start_feather_save, 3)} seconds")

        print("\n📌 Starting to read Feather file...")
        start_feather_read = time.time()
        df_feather = pd.read_feather(FEATHER_PATH)
        end_feather_read = time.time()
        print(f"✅ Feather reading completed! Time taken: {round(end_feather_read - start_feather_read, 3)} seconds")

        pandas_title(df_data, f"{DATA_REGION} {DATA_TIME_RANGE} Credit Card Data Description (Data read from CSV)")


    process_creditcard_data()

    # Step 3: Load dataset only once (remove duplicate loading)
    try:
        df_data = pd.read_csv(FILE_PATH, encoding='utf-8')
        print(f"\n📥 Successfully loaded {DATA_REGION} {DATA_TIME_RANGE} Credit Card Dataset: {FILE_PATH}")
        print(f"📊 Dataset shape: {df_data.shape} (rows: {df_data.shape[0]}, columns: {df_data.shape[1]})")

        # Key fix: Check if required columns exist
        required_columns = ['Class', 'Amount']
        missing_columns = [col for col in required_columns if col not in df_data.columns]
        if missing_columns:
            print(f"❌ Error: Missing required columns: {missing_columns}")
            exit()
    except FileNotFoundError:
        print(f"\n❌ Error: File not found at {FILE_PATH}")
        exit()
    except Exception as e:
        print(f"\n❌ Error loading file: {str(e)}")
        exit()

    # Step 4: Memory usage analysis
    memory_result = calculate_memory_usage(df_data)
    plot_memory_usage(memory_result)
    print("\n" + "=" * 100)
    print(f"📋 {DATA_REGION} {DATA_TIME_RANGE} Credit Card Dataset - Memory Usage Summary (MB)")
    print("=" * 100)
    print(memory_result.to_string(index=False))
    print("=" * 100)

    # Step 5: Memory optimization
    df_optimized = reduce_memory_usage(df_data.copy(), verbose=True)
    memory_original = calculate_memory_usage(df_data, "Original")
    memory_optimized = calculate_memory_usage(df_optimized, "Optimized")
    memory_comparison = pd.merge(
        memory_original, memory_optimized, on="Column Name", how="left"
    )
    memory_comparison["Reduction (MB)"] = memory_comparison["Original Memory Usage (MB)"] - memory_comparison[
        "Optimized Memory Usage (MB)"]
    plot_memory_comparison(memory_comparison)
    print("\n" + "=" * 120)
    print(f"📋 {DATA_REGION} {DATA_TIME_RANGE} Credit Card Dataset - Memory Usage Comparison Report")
    print("=" * 120)
    print(memory_comparison.round(4).to_string(index=False))
    print("=" * 120)

    # Step 6: Structured memory information
    info_original = get_info_as_dataframe(df_data)
    info_optimized = get_info_as_dataframe(df_optimized)
    print("\n===== Original Data Info Details =====")
    print(info_original.round(4).to_string(index=False))
    print("\n===== Optimized Data Info Details =====")
    print(info_optimized.round(4).to_string(index=False))

    # Step 7: Save memory analysis report
    save_path = "/Users/pro/Jia/durham project date/creditcard_memory_analysis.csv"
    final_report = pd.merge(
        info_original, info_optimized, on="Column Name", suffixes=("_Original", "_Optimized"), how="left"
    )
    final_report["Memory Reduction (MB)"] = final_report["Memory Usage (MB)_Original"] - final_report[
        "Memory Usage (MB)_Optimized"]
    final_report["Reduction %"] = (
            final_report["Memory Reduction (MB)"] / final_report["Memory Usage (MB)_Original"] * 100
    ).round(2)
    final_report.loc[final_report["Column Name"] == "Total", "Reduction %"] = (
            final_report.loc[final_report["Column Name"] == "Total", "Memory Reduction (MB)"] / final_report.loc[
        final_report["Column Name"] == "Total", "Memory Usage (MB)_Original"
    ] * 100
    ).round(2)
    final_report.to_csv(save_path, index=False)
    print(f"\n💾 {DATA_REGION} {DATA_TIME_RANGE} Analysis report saved! Save path: {save_path}")

    # Step 8: Memory optimization summary
    print("\n" + "=" * 120)
    print(f"📊 {DATA_REGION} {DATA_TIME_RANGE} Credit Card Dataset Memory Optimization Analysis - Final Summary")
    print("=" * 120)
    total_original = info_original.loc[info_original["Column Name"] == "Total", "Memory Usage (MB)"].values[0]
    total_optimized = info_optimized.loc[info_optimized["Column Name"] == "Total", "Memory Usage (MB)"].values[0]
    total_reduction = total_original - total_optimized
    reduction_percent = (total_reduction / total_original) * 100
    print(f"📈 Original total memory: {total_original:.2f} MB")
    print(f"📉 Optimized total memory: {total_optimized:.2f} MB")
    print(f"🔻 Total memory reduction: {total_reduction:.2f} MB ({reduction_percent:.1f}%)")
    print("=" * 120)

    # Step 9: Missing value processing
    df_data_processing = df_data.copy()
    missing_summary = df_data_processing.isnull().sum().to_frame('Number of Missing Values')
    missing_summary['Percentage of Missing Values(%)'] = (df_data_processing.isnull().sum() / len(
        df_data_processing)) * 100
    missing_summary = missing_summary.T
    pandas_title(missing_summary.style.format('{:.0f}'), f'{DATA_TIME_RANGE} Number and Percentage of Missing Values')

    # Step 10: Duplicate value processing
    duplicate_rows = df_data_processing[df_data_processing.duplicated()]
    pandas_title(duplicate_rows.head(5).style.format('{:.4f}'), f'{DATA_TIME_RANGE} Duplicate Values (First 5 Rows)')

    duplicate_stats = df_data_processing.duplicated().value_counts()
    pandas_title(duplicate_stats, f"{DATA_TIME_RANGE} Duplicate Value Statistics (Row Count)")

    pandas_title(f"Original dataset total rows: {len(df_data_processing)}", f"{DATA_TIME_RANGE} Data Info Before Duplicate Removal")
    df_data_processing.drop_duplicates(inplace=True)
    pandas_title(f"Dataset total rows after duplicate removal: {len(df_data_processing)}",
                 f"{DATA_TIME_RANGE} Data Info After Duplicate Removal")
    pandas_title(
        df_data_processing.duplicated().value_counts(),
        f"{DATA_TIME_RANGE} Duplicate Value Statistics After Removal (Should be all False)"
    )
    deleted_dup_rows = len(df_data) - len(df_data_processing)
    pandas_title(f"Number of duplicate rows deleted: {deleted_dup_rows}", f"{DATA_TIME_RANGE} Duplicate Removal Summary")

    # Step 11: Unique value calculation
    unique_values_df = df_data_processing.nunique().to_frame(name="Quantity").T
    pandas_title(unique_values_df, f'{DATA_TIME_RANGE} Unique values (per column)')

    # Step 12: Memory optimization + duplicate removal
    df_data_processing = reduce_memory_usage(df_data_processing, verbose=True)
    float_cols = df_data_processing.select_dtypes(include=['float32', 'float16']).columns
    df_data_processing = df_data_processing.astype({col: 'float64' for col in float_cols})
    print(f"✅ Restored {len(float_cols)} columns to float64")

    # Step 13: Generate analysis report
    print("\n🔧 Generating report... (about 1 minute for large datasets)")
    profile = ProfileReport(
        df_data_processing,
        title=f"{DATA_REGION} {DATA_TIME_RANGE} Credit Card Dataset Analysis Report",
        html={"style": {"primary_color": "#FA0087"}},
        minimal=True
    )
    profile.to_file(REPORT_PATH)
    report_abs_path = os.path.abspath(REPORT_PATH)
    webbrowser.open(f"file://{report_abs_path}")

    # Step 14: Donut pie chart
    labels, counts = np.unique(df_data_processing.Class, return_counts=True)
    plot_labels = ['Legal', 'Fraudulent']
    colors = ['#66b3ff', '#ff6666']
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=plot_labels,
        colors=colors,
        autopct='%1.2f%%',
        startangle=90,
        pctdistance=0.85,
        wedgeprops=dict(width=0.4)
    )
    plt.setp(autotexts, size=12, weight="bold", color="white")
    plt.setp(texts, size=14, weight="bold")
    ax.text(0, 0, 'Transactions', ha='center', va='center', fontsize=20, weight='bold')
    ax.set_title(f"{DATA_REGION} {DATA_TIME_RANGE} Percentage Analysis of Transaction Class", fontsize=16, pad=20)
    plt.tight_layout()
    plt.show()
    print("\n🎉 Pie chart displayed in PyCharm's Plots panel!")

    # Step 15: Amount distribution box plot
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    ax = sns.boxplot(data=df_data_processing, y='Amount', x='Class', hue="Class", dodge=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Legal", "Fraud"])
    ax.set_xlabel("Transaction Type")
    plt.title(f"{DATA_REGION} {DATA_TIME_RANGE} Distribution variable Amount", fontsize=24, fontweight="bold")
    plt.show()

    # Step 16: Amount descriptive statistics
    report_fraud = describe(df_data_processing[df_data_processing['Class'] == 1]['Amount'].astype("float32"))._asdict()
    report_legal = describe(df_data_processing[df_data_processing['Class'] == 0]['Amount'].astype("float32"))._asdict()
    report_amount = pd.DataFrame([report_legal, report_fraud], columns=report_legal.keys(), index=['Legal', 'Fraud'])
    print(f"\n{'=' * 20} {DATA_TIME_RANGE} Describe variable Amount processed {'=' * 20}")
    print(report_amount.to_string())
    print('=' * 75)

    # Step 17: Winsorized Amount box plot
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    ax = sns.boxplot(data=df_data_processing, y='Amount', x='Class', hue="Class", dodge=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Legal", "Fraud"])
    ax.set_xlabel("Transaction Type")
    plt.title(f"{DATA_REGION} {DATA_TIME_RANGE} Distribution variable Amount winsorize", fontsize=24, fontweight="bold")
    plt.show()

    # Step 18: Geometric statistics + Winsorization
    amount_filtered = df_data_processing["Amount"][df_data_processing["Amount"] > 0].astype("float32")
    print(f'\n{DATA_TIME_RANGE} Weighted geometric mean for data Amount = {gmean(amount_filtered)}')
    print(f'{DATA_TIME_RANGE} Geometric standard deviation for data Amount = {gstd(amount_filtered)}\n')

    amount_winsorize = winsorize(df_data_processing['Amount'].astype("float32"), limits=[0, 0.002])
    report_dict = describe(amount_winsorize)._asdict()
    report_amount_winsorize = pd.DataFrame([report_dict], columns=report_dict.keys(), index=['Amount winsorize'])
    print(f"{'=' * 20} {DATA_TIME_RANGE} Describe amount_winsorize {'=' * 20}")
    print(report_amount_winsorize)

    winsorized_data_no_zeros = amount_winsorize.data[amount_winsorize.data != 0]
    print(f'\n{DATA_TIME_RANGE} Weighted geometric mean for data winsorize Amount = {gmean(winsorized_data_no_zeros)}')
    print(f'{DATA_TIME_RANGE} Geometric standard deviation for data winsorize Amount = {gstd(winsorized_data_no_zeros)}')

    df_data_processing["Amount"] = amount_winsorize.data
    print(f"\n{DATA_TIME_RANGE} Updated DataFrame Summary (Amount column is now Winsorized):")
    print(df_data_processing[['Amount', 'Class']].head())

    # Step 19: Correlation analysis (fix column name access)
    # Ensure columns exist before access
    if 'Class' in df_data_processing.columns:
        data_corre_class = df_data_processing.corr()['Class'].sort_values(ascending=True).reset_index().iloc[:-1]
        fig1 = go.Figure()
        fig1.add_trace(
            go.Bar(
                x=data_corre_class['index'],
                y=data_corre_class['Class'],
                opacity=0.8,
                marker=dict(
                    cmax=1,
                    cmin=-1,
                    color=data_corre_class['Class'],
                    showscale=True,
                    colorbar={"title": "Correlation"}
                )
            )
        )
        fig1.update_xaxes(tickangle=60, tickfont=dict(size=10), automargin='height')
        fig1.update_layout(
            title_text=f'{DATA_REGION} {DATA_TIME_RANGE} Graphic correlation variable Class',
            xaxis_title="Feature",
            yaxis_title="Correlation"
        )
        fig1.show()

    if 'Amount' in df_data_processing.columns:
        data_corre_amount = df_data_processing.corr()['Amount'].sort_values(ascending=True).reset_index().iloc[:-1]
        fig2 = go.Figure()
        fig2.add_trace(
            go.Bar(
                x=data_corre_amount['index'],
                y=data_corre_amount['Amount'],
                opacity=0.8,
                marker=dict(
                    cmax=1,
                    cmin=-1,
                    color=data_corre_amount['Amount'],
                    showscale=True,
                    colorbar={"title": "Correlation"}
                )
            )
        )
        fig2.update_xaxes(tickangle=60, tickfont=dict(size=10), automargin='height')
        fig2.update_layout(
            title_text=f'{DATA_REGION} {DATA_TIME_RANGE} Graphic correlation variable Amount',
            xaxis_title="Feature",
            yaxis_title="Correlation"
        )
        fig2.show()

    # Step 20: Time/Amount histogram
    font_settings = {'family': 'verdana', 'size': 16, 'color': 'white'}
    if 'Time' in df_data_processing.columns and 'Class' in df_data_processing.columns:
        fig1 = px.histogram(df_data_processing, x="Time", color="Class", opacity=0.8, barmode='overlay')
        fig1.update_layout(title=f"{DATA_REGION} {DATA_TIME_RANGE} Histogram Time", font=font_settings)
        fig1.show()

    if 'Amount' in df_data_processing.columns and 'Class' in df_data_processing.columns:
        fig2 = px.histogram(df_data_processing, x="Amount", color="Class", opacity=0.8, barmode='overlay', nbins=200)
        fig2.update_layout(title=f"{DATA_REGION} {DATA_TIME_RANGE} Histogram Amount", font=font_settings)
        fig2.show()

    # Step 21: Data scaling + SMOTE
    scaler = StandardScaler()
    df_data_scaled = scaler.fit_transform(df_data_processing)
    df_data_scaled = pd.DataFrame(df_data_scaled, columns=df_data_processing.columns)

    X = df_data_scaled.drop(['Class'], axis=1) if 'Class' in df_data_scaled.columns else df_data_scaled
    y = df_data_processing['Class'] if 'Class' in df_data_processing.columns else pd.Series()
    if not y.empty:
        print(f"{DATA_TIME_RANGE} Original class distribution: {y.value_counts().to_dict()}")

        sm = SMOTE(random_state=42)
        X_resampled, y_resampled = sm.fit_resample(X, y)
        print(f"{DATA_TIME_RANGE} SMOTE applied successfully.")
        print(f"{DATA_TIME_RANGE} Resampled class distribution: {y_resampled.value_counts().to_dict()}")

        # Key fix: Split data in Step 21 to avoid dependency on other scopes
        X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

    # Step 22: Confusion matrix visualization
    if not y.empty and 'Class' in df_data_processing.columns:
        model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42, n_jobs=4)  # 补充n_jobs=4
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cm_data = confusion_matrix(y_test, y_pred)
        matrix_confusion_plotly(cm_data, f"{DATA_TIME_RANGE} Random Forest (SMOTE Balanced)")

    # Step 23: Model training + cross validation (fix decision tree column name error)
    if not y.empty:
        cv = ShuffleSplit(n_splits=3, test_size=0.2, random_state=0)
        reg_classifier = {
            'LogisticRegression': LogisticRegression(),
            'RandomForestClassifier': RandomForestClassifier(n_jobs=4),
            'DecisionTreeClassifier': DecisionTreeClassifier(),
            'KNeighborsClassifier': KNeighborsClassifier(n_jobs=4),
        }
        params = {
            'LogisticRegression': {
                "C": np.logspace(-4, 4, 4),
                "penalty": ['l2'],
                "solver": ['lbfgs'],
                'max_iter': [1000],
                'random_state': [42]
            },
            'RandomForestClassifier': {
                "n_estimators": [64],
                "max_depth": [32],
                'random_state': [42]
            },
            'DecisionTreeClassifier': {
                "max_depth": [32],
                'random_state': [42]
            },
            'KNeighborsClassifier': {
                'n_neighbors': [3],
                'weights': ['distance']
            }
        }
        common_params = {
            "X": X_resampled,
            "y": y_resampled,
            "train_sizes": np.linspace(0.2, 1.0, 5),
            "cv": cv,
            "score_type": "both",
            "n_jobs": 4,
            "line_kw": {"marker": "o"},
            "std_display_style": "fill_between",
            "score_name": "Accuracy"
        }

        models_best = {}
        models_names = []
        test_scores = []
        train_scores = []

        for name, reg in tqdm(reg_classifier.items()):
            grid_reg = GridSearchCV(reg, params.get(name), n_jobs=4, cv=cv).fit(X_resampled, y_resampled)
            print(f'\n├── {DATA_TIME_RANGE} GridSearchCV of {name}:')
            print(f'\t├── Best Estimator: {grid_reg.best_estimator_}')
            print(f'\t├── Best Recall Score (Train): {grid_reg.best_score_:.4f}')

            models_best[name] = grid_reg.best_estimator_
            # Fix: Use global X_train/y_train from Step 21 to avoid scope issues
            model = grid_reg.best_estimator_.fit(X_train, y_train)
            prediction = model.predict(X_test)

            report_dict = classification_report(y_test, prediction, output_dict=True)
            df_report = pd.DataFrame(report_dict).T
            pandas_title(df_report, f'{DATA_TIME_RANGE} Report metrics of best estimator {name}')

            models_names.append(name)
            test_scores.append(model.score(X_test, y_test) * 100)
            train_scores.append(model.score(X_train, y_train) * 100)

            cm = confusion_matrix(y_test, prediction)
            matrix_confusion_plotly(cm, f"{DATA_TIME_RANGE} {name}")

            plt.figure(figsize=(9, 7))
            visualizer = ClassPredictionError(grid_reg.best_estimator_, classes=['Legal', 'Fraud'])
            visualizer.fit(X_train, y_train)
            visualizer.score(X_test, y_test)
            visualizer.show()

            plt.figure(figsize=(9, 9))
            LearningCurveDisplay.from_estimator(grid_reg.best_estimator_, **common_params, ax=plt.gca())
            plt.title(f"{DATA_REGION} {DATA_TIME_RANGE} Learning Curve for {name}", fontsize=18, fontweight="bold")
            plt.show()

            if name == 'DecisionTreeClassifier':
                plt.figure(figsize=(12, 12))
                # Fix decision tree column name KeyError: Use feature names from current data (excluding Class)
                feature_names = X.columns.tolist() if hasattr(X, 'columns') else [f'Feature_{i}' for i in
                                                                                  range(X.shape[1])]
                plot_tree(grid_reg.best_estimator_, feature_names=feature_names,
                          class_names=['Legal', 'Fraud'], filled=True, max_depth=2)
                plt.title(f"{DATA_REGION} {DATA_TIME_RANGE} Decision tree for {name}", fontsize=20, fontweight='bold')
                plt.show()

            print('\n' + '_' * 85 + '\n')

    # Step 24: ROC curve + score comparison (Reuse the optimal model of Step23 to avoid repeated training.)
    if not y.empty and 'Class' in df_data_processing.columns:
        # Core Modification 1: Directly reuse the well-trained models_best from Step23, no need to re-initialize/re-train
        # (Remove the original reg_classifiers dictionary and for-loop training logic)
        print(f"{DATA_TIME_RANGE} Using best models from Step23 for ROC...")

        # Core Modification 2: Only initialize the simplified version of the model (to reduce complexity) if models_best is empty (extreme case)
        if not models_best:
            reg_classifiers = {
                'LogisticRegression': LogisticRegression(max_iter=1000),
                # Reduce the complexity of RandomForest: n_estimators from 64 to 10, reducing the amount of calculation.
                'RandomForestClassifier': RandomForestClassifier(n_estimators=10, max_depth=5, n_jobs=4),
                'DecisionTreeClassifier': DecisionTreeClassifier(max_depth=5),
                'KNeighborsClassifier': KNeighborsClassifier(n_neighbors=3, n_jobs=4)
            }
            models_best = {}
            models_names = []
            test_scores = []
            train_scores = []
            print(f"{DATA_TIME_RANGE} Training simplified models for ROC...")
            for name, model in tqdm(reg_classifiers.items()):
                model.fit(X_train, y_train)
                models_best[name] = model
                models_names.append(name)
                train_scores.append(model.score(X_train, y_train) * 100)
                test_scores.append(model.score(X_test, y_test) * 100)
        else:
            # Reuse models_best from Step23 to directly calculate the scores
            models_names = list(models_best.keys())
            test_scores = []
            train_scores = []
            for name, model in models_best.items():
                train_scores.append(model.score(X_train, y_train) * 100)
                test_scores.append(model.score(X_test, y_test) * 100)

        print(f"{DATA_TIME_RANGE} Displaying ROC Curves...")
        RocCurves_plotly(models_best, X_test, y_test)

        print(f"{DATA_TIME_RANGE} Displaying Score Comparisons...")
        # Fix: Ensure column names match subsequent access
        dict_models_scores = {
            'Model': models_names,
            'Test Score': test_scores,
            'Train Score': train_scores
        }
        df_scores = pd.DataFrame(dict_models_scores)

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            y=df_scores['Test Score'],
            x=df_scores['Model'],
            name='Test Scores',
            marker_color='indianred'
        ))
        fig_bar.add_trace(go.Bar(
            y=df_scores['Train Score'],
            x=df_scores['Model'],
            name='Train Scores',
            marker_color='lightsalmon'
        ))

        fig_bar.update_layout(
            barmode='group',
            xaxis_tickangle=-45,
            title=f"{DATA_REGION} {DATA_TIME_RANGE} Comparative Scores (Test vs Train) for Best Classifiers",
            legend_title="Dataset Split",
            width=900,
            height=600
        )
        fig_bar.update_yaxes(tickfont=dict(family='Arial', size=14), title="Accuracy (%)")
        fig_bar.update_xaxes(tickfont=dict(family='Arial', size=14))
        fig_bar.show()