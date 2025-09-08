# Point Cloud Processing Pipeline

This repository contains the point cloud processing pipeline developed for my MSc research project.  
The pipeline supports **3D scan pre-processing, registration, noise analysis, and statistical evaluation** using real-world geometries.  

It is part of the study presented in:  
> Roshan Adikari, *Object-Driven Evaluation of Stereo Depth vs. Laser Triangulation Based 3D Scanning: A Quantitative Study Using Real-World Geometries*, MSc Thesis / Journal Paper (reference to be updated).

---

## 📂 Repository Structure

.
├── downsampledBase/          # Downsampled point clouds
├── images_of_outliers/       # Plots of detected outliers
├── initTransformation/       # Initial transformation matrices
├── objects/                  # Input object data
├── plots/                    # Statistical and evaluation plots
├── preProcessPcd/            # Pre-processed point clouds
├── stls/                     # STL models for generating point clouds
├── ScreenCamera_*.json       # Camera parameter configuration files
├── calStat.py                # Statistical analysis script
├── calculated_stats.csv      # Output from statistical calculations
├── icpRegistration.py        # Iterative Closest Point (ICP) registration
├── noiseCal.py               # Noise analysis script
├── registration_results.csv  # Output from ICP registration

---

## 🚀 Features

- Generate **point clouds from STL files**  
- **Pre-process** scans (downsampling, filtering, transformations)  
- Perform **ICP Registration** (`icpRegistration.py`)  
- Conduct **Noise Analysis** (`noiseCal.py`)  
- Run **Statistical Calculations** (`calStat.py`)  
- Generate **plots and evaluation graphs**  

---

## ⚙️ Installation

Clone this repository:
git clone https://github.com/RoshanAdi/PcdProcessingPipeline.git


Install dependencies:
pip install -r requirements.txt

**Requirements:**
- Python ≥ 3.8  
- Open3D  
- NumPy  
- Matplotlib  
- Pandas  

---

## 📖 Usage

### 1. Pre-process Point Clouds
Point cloud pre-processing (downsampling, filtering, etc.) is handled inside `preProcessPcd/`.  
STL files stored in `stls/` can be converted to point clouds prior to registration.

### 2. Run ICP Registration
python icpRegistration.py
Results are saved in `registration_results.csv`.

### 3. Perform Noise Analysis
python noiseCal.py

Outputs are saved for inspection.

### 4. Calculate Statistics

python calStat.py
Results are stored in `calculated_stats.csv`.  

---

## 📊 Outputs

- **Registration Results** → `registration_results.csv`  
- **Statistical Results** → `calculated_stats.csv`  
- **Plots & Graphs** → `plots/` and `images_of_outliers/`  

---

## 📖 Reference

If you use this repository, please cite:  

> Roshan Adikari, *Object-Driven Evaluation of Stereo Depth vs. Laser Triangulation Based 3D Scanning: A Quantitative Study Using Real-World Geometries*, MSc Thesis / Journal Paper (reference to be updated).

---

## 📝 Notes

- 3D scans are stored separately and are not included in this repository.  
- STL-to-point cloud generation must be completed before running the pipeline.  
- `ScreenCamera_*.json` files store camera parameters used for reproducibility.  

---

## 📌 License

This project is released under the [MIT License](LICENSE).  
You are free to use and adapt the code with proper citation.  
