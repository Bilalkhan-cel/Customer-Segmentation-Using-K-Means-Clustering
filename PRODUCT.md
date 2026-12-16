# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack
Flask with plain HTML, CSS and JavaScript (user's choice of Flask; no heavy libraries).

## Users
Students presenting a machine-learning project to their teacher, usually on a projector or laptop in a classroom. The teacher needs to understand the findings quickly and check the method.

## Product Purpose
Show how K-Means splits 5,838 real customers into four groups, what each group is like, and how the model was improved step by step. Success: the teacher understands the segments and the method without extra explanation.

## Positioning
The animation is the real algorithm running on the real customers, not an illustration of it.

## Capabilities and Constraints
- K-Means only. No deep learning and no other algorithms.
- Few libraries: Flask, pandas, scikit-learn, openpyxl.
- The end of the page explains each trained version, what was changed, and the accuracy it reached.
- Visitors can enter a customer and see which segment they fall into.
- K-Means has no built-in accuracy. "Accuracy" here always means: predicting who buys again in the next 90 days.

## Evidence on Hand
- `model/results.json`: every number the UI may show (created by `train.py`).
- Dataset: UCI Online Retail II, a UK online gift shop, Dec 2009 to Dec 2011.
- No company name, logo, testimonials or customer names exist. Do not invent them.

## Brand Commitments
- The user wants the UI to be beautiful, strongly animated, and clear enough to present from.

## Product Principles
1. Explain in plain words first, technical terms second.
2. Every moving thing shows something true about the data.
3. Be honest about weak scores and say why they happen.

## Assumptions
Audience and setting come from the user's brief ("when a teacher is we are presenting"). Inferred: projector or laptop first, phones second.
