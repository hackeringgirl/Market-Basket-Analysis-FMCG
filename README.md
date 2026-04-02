# 🛒 Market Basket Analysis – FMCG

An Association Rule Mining project that finds which grocery/FMCG products are frequently purchased together — the same technology used by Amazon and Flipkart for "Frequently Bought Together" recommendations.

## 📌 Project Overview

Market Basket Analysis helps retailers understand buying patterns, optimize shelf placement, create bundle offers, and power recommendation engines.

## 🧠 What I Built

- Simulated 2,000 grocery transactions with realistic product co-occurrence patterns
- Implemented the **Apriori Algorithm** from scratch (no external libraries)
- Generated Association Rules ranked by Lift, Support, and Confidence
- Built product recommendation engine from the rules

## 📐 Key Concepts

| Term | Meaning |
|------|---------|
| **Support** | How often items appear together (e.g., 30% of transactions) |
| **Confidence** | If A is bought, how often is B also bought |
| **Lift** | Lift > 1 means buying A genuinely increases likelihood of buying B |

## 🔍 Sample Rules Found

| If Customer Buys | Recommend | Confidence | Lift |
|-----------------|-----------|------------|------|
| Milk | Tea | 85% | 2.1 |
| Rice | Dal | 90% | 2.4 |
| Bread | Butter | 80% | 1.9 |
| Chips | Juice | 70% | 1.8 |

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas & NumPy | Data generation & manipulation |
| Itertools | Generating item combinations |
| Matplotlib & Seaborn | Co-occurrence heatmap & charts |

## 📁 Files

```
05-market-basket/
├── market_basket_analysis.py    # Main script
├── transactions_fmcg.csv        # Simulated transaction data
├── association_rules.csv        # Output rules table
├── market_basket_dashboard.png  # Visual dashboard
└── README.md
```

## 🚀 How to Run

```bash
pip install pandas numpy matplotlib seaborn
python market_basket_analysis.py
```

## 💡 Business Application

Retailers can use these rules to:
- Place associated products near each other on shelves
- Create combo discount offers
- Power "also bought" recommendation sections on their website

## 👩‍💻 Author

**hackeringgirl** — Built as part of my Data Analytics & Cybersecurity portfolio
