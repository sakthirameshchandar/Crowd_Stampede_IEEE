Crowd Instability Prediction Using YOLO and GNN

Overview

This project presents an AI-based framework for crowd monitoring and
instability prediction from video footage.

The system processes crowd videos frame-by-frame, detects people using
YOLO, extracts spatial crowd information, constructs a graph
representing relationships between nearby people, and calculates a Crowd
Instability Score for identifying potentially unstable crowd conditions.

The project is designed as a prototype for research and IEEE-paper
experimentation.

Pipeline

Input Crowd Videos
        |
        v
YOLO Person Detection
        |
        v
Person Count + Centroid Coordinates
        |
        v
Crowd Density and Spatial Features
        |
        v
Spatial Crowd Graph
        |
        v
Graph Neural Network (GNN)
        |
        v
Crowd Instability Score
        |
        v
Stable / Unstable Prediction
        |
        +------------------+
        |                  |
        v                  v
 Output Videos          Graphs

Main Features

Process multiple crowd videos automatically.

Detect people using YOLO.

Estimate the number of people in each processed frame.

Extract person-centroid coordinates.

Estimate crowd density.

Calculate nearest-person spatial distance.

Construct a spatial crowd graph.

Apply a GCN-based graph neural network prototype.

Calculate a Crowd Instability Score.

Classify frames as STABLE or UNSTABLE.

Generate annotated output videos.

Generate CSV results.

Generate research-oriented graphs.

Generate crowd-density heatmaps.

Generate spatial crowd graphs.

Generate GNN explanation-style graph visualizations.

Generate instability-over-time plots.

Requirements

Recommended environment:

Google Colab

Python 3.x

NVIDIA GPU recommended, but CPU can also be used

Python packages:

ultralytics
torch
torch-geometric
opencv-python
matplotlib
pandas
scikit-learn
networkx

Input Data

Place the crowd videos in the Google Colab /content directory.

Supported video formats:

.mp4
.avi
.mov
.mkv
.webm

The program automatically searches /content for video files, so all
available videos can be processed without manually specifying each
filename.

Example:

/content/
├── video1.mp4
├── video2.mp4
├── video3.mp4
├── video4.mp4
├── video5.mp4
├── video6.mp4
└── video7.mp4

Installation

Run:

!pip install -q ultralytics torch-geometric opencv-python matplotlib pandas scikit-learn networkx

YOLO Model

The project uses the YOLO model for person detection.

The model is loaded with:

from ultralytics import YOLO

model = YOLO("yolo11n.pt")

Only the COCO person class is processed.

classes=[0]

Crowd Graph

Each detected person is represented as a node.

Node features include:

Normalized X coordinate

Normalized Y coordinate

Distance from image center

Local neighbor count

Edges are created between people who are spatially close to each other.

Conceptually:

Person A ----- Person B
    \             /
     \           /
      Person C
          |
       Person D

This graph represents local interactions within the crowd.

GNN

The prototype uses a Graph Convolutional Network (GCN).

Architecture:

Node Features
      |
      v
GCN Layer 1
      |
      v
ReLU
      |
      v
GCN Layer 2
      |
      v
ReLU
      |
      v
Graph Mean Pooling
      |
      v
Fully Connected Layer
      |
      v
Prediction

The implementation uses GCNConv from PyTorch Geometric.

Crowd Instability Score

The prototype combines measurable crowd features and the GNN output.

The feature-based component considers:

Crowd density

Person proximity

Crowd size

The resulting score is normalized between:

0.0 -------------------------- 1.0
Stable                    Highly unstable

A prototype decision threshold of 0.50 is used:

Score < 0.50  -> STABLE
Score >= 0.50 -> UNSTABLE

Output

The system creates an outputs directory.

Example:

outputs/
├── video1_crowd_prediction.mp4
├── video2_crowd_prediction.mp4
├── video3_crowd_prediction.mp4
├── video4_crowd_prediction.mp4
├── video5_crowd_prediction.mp4
├── video6_crowd_prediction.mp4
├── video7_crowd_prediction.mp4
├── crowd_prediction_results.csv
└── video_summary.csv

Annotated Videos

The output videos contain:

YOLO person detections

Number of detected people

Crowd Instability Score

Stable/Unstable prediction

Spatial graph connections

Example overlay:

People: 35
Instability Score: 0.673
Prediction: UNSTABLE

CSV Results

crowd_prediction_results.csv contains frame-level information:

video
frame
people
density
average_distance
gnn_probability
instability_score
prediction

video_summary.csv contains video-level summary information such as
average and maximum crowd size and instability.

Generated Graphs

The project creates a graphs directory.

graphs/
├── 01_crowd_density_heatmap.png
├── 02_spatial_crowd_graph.png
├── 03_gnn_explanation_graph.png
├── 04_crowd_instability_score.png
├── video1_instability.png
├── video1_people_count.png
├── ...
└── overall_instability_comparison.png

These figures can be used as visual results during experimentation and
can be further edited for IEEE publication formatting.

Research Interpretation

The framework is intended to support early identification of potentially
dangerous crowd conditions.

A high instability score may indicate:

High crowd density

Small interpersonal distances

Strong local crowd connectivity

Increased concentration of people

A low score indicates relatively sparse or spatially separated crowd
conditions.

Important Experimental Limitation

The included GCN is a prototype unless it has been trained using
properly labeled crowd data.

Therefore, the current pipeline should not claim that its accuracy,
precision, recall, or F1-score represents validated GNN performance
unless ground-truth labels and a proper training/testing procedure are
provided.

For a publishable experiment, the recommended workflow is:

Videos
   |
   v
Ground-truth labeling
   |
   v
Training / Validation / Test split
   |
   v
Train GNN
   |
   v
Test GNN
   |
   +--> Accuracy
   +--> Precision
   +--> Recall
   +--> F1-score
   +--> Confusion Matrix
   +--> ROC/AUC
   +--> Explainability

Recommended IEEE Results

For an IEEE paper, useful result figures include:

YOLO crowd detection output.

Crowd density heatmap.

Spatial crowd graph.

GNN explanation graph.

Crowd Instability Score versus frame number.

Crowd population versus frame number.

Comparison of instability scores across videos.

Confusion matrix.

Accuracy/precision/recall/F1 comparison.

Explainable-AI feature importance.

Project Structure

Crowd_GNN_Project/
│
├── crowd.py
├── README.md
│
├── videos/
│   ├── video1.mp4
│   ├── video2.mp4
│   └── ...
│
├── outputs/
│   ├── annotated videos
│   ├── crowd_prediction_results.csv
│   └── video_summary.csv
│
└── graphs/
    ├── density heatmaps
    ├── spatial graphs
    ├── GNN explanation graphs
    └── instability plots

How to Run in Google Colab

Open a new Google Colab notebook.

Upload the crowd videos to /content.

Create outputs and graphs folders.

Install the required packages.

Run the complete crowd-processing program.

Wait for all videos to finish processing.

Open the outputs folder to inspect the generated videos and CSV
files.

Open the graphs folder to inspect the generated research figures.

Future Improvements

Train the GNN using labeled crowd-instability data.

Use GAT or GraphSAGE for comparison.

Add temporal information between consecutive frames.

Add optical-flow-based motion features.

Use explainable AI methods such as GNNExplainer.

Add automatic ground-truth labeling workflow.

Evaluate using accuracy, precision, recall, F1-score and ROC-AUC.

Perform cross-validation across multiple videos.

Compare YOLO model variants.

Optimize the system for real-time crowd monitoring.
