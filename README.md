# Crowd Navigation Simulator

A simulator designed for training **Deep Reinforcement Learning (DRL)** algorithms in dynamic, human-populated environments.

---

## System Prerequisites

This project assumes you are running **Ubuntu**.

Before cloning the repository, update your system packages and install the required Python development tools and media encoders (used for rendering simulation videos/GIFs).

```bash
sudo apt-get update
sudo apt-get install -y python3-pip python3-dev ffmpeg
```

---

## Installation

Follow the steps below to clone the repository and install all required dependencies.

### 1. Clone the Repository

```bash
git clone https://github.com/WiliMayo/crowdnav_gym.git
```

### 2. Navigate to the Project Directory

```bash
cd crowdnav_gym
```

### 3. Install Python Dependencies

Make sure the `requirements.txt` file is located in the project root directory.

Then run:

```bash
pip3 install -r requirements.txt
```

If you encounter permission issues during installation, try:

```bash
pip3 install --user -r requirements.txt
```

---

## Running the Training

From the **root directory** of the project, export the current directory to `PYTHONPATH`:

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)
```

Then navigate to the training module:

```bash
cd crowd_nav
```

### Training with SARL Policy

```bash
python3 train.py --policy sarl --output_dir data/output_sarl --gpu
```

### Training with LSTM-RL Policy

```bash
python3 train.py --policy lstm_rl --output_dir data/output_lstm --gpu
```

## Testing

for make a test, run the follow command inside **crowd_nav** folder:

```bash
python3 test.py --model_dir data/[name of the model folder] --visualize --test_case 0 --video_file ./test_results
```

---

## Notes

- Ensure your environment has **GPU support** configured if you plan to use the `--gpu` flag.
- Python dependencies must be installed before running training scripts.
- Ubuntu-based systems are recommended for compatibility.

---
