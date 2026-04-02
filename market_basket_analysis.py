"""
Market Basket Analysis – FMCG
================================
Finds which products are frequently bought together
using the Apriori algorithm (Association Rule Mining).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ── 1. GENERATE TRANSACTION DATA ─────────────────────────────────────────────

np.random.seed(42)

fmcg_products = [
    'Bread', 'Milk', 'Eggs', 'Butter', 'Cheese',
    'Rice', 'Dal', 'Oil', 'Salt', 'Sugar',
    'Tea', 'Coffee', 'Biscuits', 'Noodles', 'Soap',
    'Shampoo', 'Toothpaste', 'Detergent', 'Chips', 'Juice'
]

# Natural co-occurrence patterns
affinities = {
    ('Bread', 'Butter'): 0.8,
    ('Bread', 'Eggs'): 0.7,
    ('Milk', 'Tea'): 0.85,
    ('Milk', 'Coffee'): 0.6,
    ('Rice', 'Dal'): 0.9,
    ('Rice', 'Oil'): 0.75,
    ('Shampoo', 'Soap'): 0.65,
    ('Toothpaste', 'Soap'): 0.6,
    ('Chips', 'Juice'): 0.7,
    ('Noodles', 'Eggs'): 0.55,
}

def generate_basket():
    basket = set()
    # Random base items
    base = np.random.choice(fmcg_products,
                            size=np.random.randint(2, 7), replace=False)
    basket.update(base)
    # Add affinity items
    for item in list(basket):
        for (a, b), prob in affinities.items():
            if a == item and np.random.random() < prob:
                basket.add(b)
            elif b == item and np.random.random() < prob:
                basket.add(a)
    return list(basket)

n_transactions = 2000
transactions = [generate_basket() for _ in range(n_transactions)]

# Save transactions
trans_df = pd.DataFrame({'transaction_id': range(1, n_transactions + 1),
                         'items': [', '.join(t) for t in transactions]})
trans_df.to_csv('transactions_fmcg.csv', index=False)
print(f"✅ Generated {n_transactions} transactions")
print(f"Avg basket size: {np.mean([len(t) for t in transactions]):.1f} items")

# ── 2. MANUAL APRIORI (no mlxtend dependency) ─────────────────────────────────

def get_support(itemset, transactions):
    count = sum(1 for t in transactions if set(itemset).issubset(set(t)))
    return count / len(transactions)

# Frequent single items
min_support = 0.15
item_counts = defaultdict(int)
for t in transactions:
    for item in t:
        item_counts[item] += 1

freq_items = {item: count/n_transactions for item, count
              in item_counts.items() if count/n_transactions >= min_support}

print(f"\n📦 Frequent items (support ≥ {min_support}): {len(freq_items)}")

# Frequent pairs
min_confidence = 0.5
rules = []
items_list = list(freq_items.keys())

for a, b in combinations(items_list, 2):
    support_ab = get_support([a, b], transactions)
    if support_ab >= min_support:
        conf_ab = support_ab / freq_items[a]
        conf_ba = support_ab / freq_items[b]
        lift_ab = conf_ab / freq_items[b]
        lift_ba = conf_ba / freq_items[a]

        if conf_ab >= min_confidence:
            rules.append({'antecedent': a, 'consequent': b,
                          'support': round(support_ab, 3),
                          'confidence': round(conf_ab, 3),
                          'lift': round(lift_ab, 3)})
        if conf_ba >= min_confidence:
            rules.append({'antecedent': b, 'consequent': a,
                          'support': round(support_ab, 3),
                          'confidence': round(conf_ba, 3),
                          'lift': round(lift_ba, 3)})

rules_df = pd.DataFrame(rules).drop_duplicates()
rules_df = rules_df.sort_values('lift', ascending=False)
rules_df.to_csv('association_rules.csv', index=False)

print(f"\n🔗 Association rules found: {len(rules_df)}")
print("\nTop 10 Rules by Lift:")
print(rules_df.head(10).to_string(index=False))

# ── 3. VISUALIZATIONS ────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Market Basket Analysis – FMCG', fontsize=16, fontweight='bold')

# 3a. Top 10 Most Frequent Items
top_items = sorted(freq_items.items(), key=lambda x: x[1], reverse=True)[:10]
items_names, items_sup = zip(*top_items)
axes[0, 0].barh(items_names[::-1], [s*100 for s in items_sup[::-1]],
                color='#4CAF50', alpha=0.85)
axes[0, 0].set_title('Top 10 Most Frequent Items')
axes[0, 0].set_xlabel('Support (%)')

# 3b. Top Rules by Lift
top_rules = rules_df.head(10)
labels = [f"{r['antecedent']} → {r['consequent']}" for _, r in top_rules.iterrows()]
axes[0, 1].barh(labels[::-1], top_rules['lift'].values[::-1], color='#9C27B0', alpha=0.85)
axes[0, 1].set_title('Top Association Rules by Lift')
axes[0, 1].set_xlabel('Lift Score')
axes[0, 1].axvline(x=1, color='red', linestyle='--', alpha=0.7, label='Lift=1 (random)')
axes[0, 1].legend()

# 3c. Support vs Confidence scatter
scatter = axes[1, 0].scatter(rules_df['support'], rules_df['confidence'],
                              c=rules_df['lift'], cmap='RdYlGn', s=80, alpha=0.7)
plt.colorbar(scatter, ax=axes[1, 0], label='Lift')
axes[1, 0].set_title('Support vs Confidence (colored by Lift)')
axes[1, 0].set_xlabel('Support')
axes[1, 0].set_ylabel('Confidence')

# 3d. Item Co-occurrence Heatmap (top 8 items)
top8 = [item for item, _ in top_items[:8]]
cooccur = np.zeros((8, 8))
for i, a in enumerate(top8):
    for j, b in enumerate(top8):
        if a != b:
            cooccur[i][j] = get_support([a, b], transactions)

cooccur_df = pd.DataFrame(cooccur, index=top8, columns=top8)
sns.heatmap(cooccur_df, annot=True, fmt='.2f', cmap='Blues', ax=axes[1, 1])
axes[1, 1].set_title('Item Co-occurrence Matrix')

plt.tight_layout()
plt.savefig('market_basket_dashboard.png', dpi=150, bbox_inches='tight')
print("\n✅ Dashboard saved as market_basket_dashboard.png")
plt.show()

# ── 4. PRODUCT RECOMMENDATIONS ───────────────────────────────────────────────

print("\n" + "="*55)
print("🛒 PRODUCT RECOMMENDATIONS")
print("="*55)
print("If a customer buys → Recommend:")
for _, row in rules_df.head(8).iterrows():
    print(f"  {row['antecedent']:<15} → {row['consequent']:<15} "
          f"(Confidence: {row['confidence']*100:.0f}%, Lift: {row['lift']:.2f})")
