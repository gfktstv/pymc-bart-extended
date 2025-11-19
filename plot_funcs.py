import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def analyze_single_tree(tree):
    structure = tree.tree_structure
    nodes = list(structure.values())

    num_nodes = len(nodes)
    num_leaves = sum(node.is_leaf_node() for node in nodes)
    
    return {
        "num_nodes": num_nodes,
        "num_leaves": num_leaves,
    }

def analyze_bart_forest(all_trees):
    n_draws, n_chains, n_trees = len(all_trees), len(all_trees[0]), len(all_trees[0][0])  # Надо проверить!!!
    num_nodes_arr = []
    num_leaves_arr = []
    stats = []
    for c in range(len(all_trees)): 
        for d in range(len(all_trees[0])):
            for t in range(len(all_trees[0][0])):
                tree = all_trees[c][d][t]
                stats = analyze_single_tree(all_trees[c][d][t])
                num_nodes_arr.append(stats["num_nodes"])
                num_leaves_arr.append(stats["num_leaves"])

    summary = {
        "trees_count": len(num_nodes_arr),
        "num_nodes": np.array(num_nodes_arr),
        "num_leaves": np.array(num_leaves_arr),
    }

    return summary

def plot_bart_report(summary, bins=20):
    sns.set(style="whitegrid")
    
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes = axes.flatten()

    axes[0].hist(summary["num_nodes"], bins=bins)
    axes[0].set_title("Распределение числа узлов в деревьях")
    axes[0].set_xlabel("число узлов")
    
    axes[1].hist(summary["num_leaves"], bins=bins)
    axes[1].set_title("Распределение числа листьев")
    axes[1].set_xlabel("число листьев")

    plt.tight_layout()
    plt.show()