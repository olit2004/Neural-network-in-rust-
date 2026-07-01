# Neural Networks in Rust

A collection of Neural Network models built completely from scratch using pure Rust, without any external machine learning libraries.

## Projects

This repository contains two main implementations:

### 1. XOR Implementation (`Xor_implementation`)
A basic Multi-Layer Perceptron (MLP) designed to solve the classic XOR problem. It demonstrates the fundamental concepts of forward propagation, backpropagation, and stochastic gradient descent.

**To run:**
```bash
cd Xor_implementation
cargo run --release
```

### 2. Fashion-MNIST Classifier (`fashion_mnist_neural_net`)
A more advanced neural network built for image classification using the Fashion-MNIST dataset. It features He initialization, ReLU and Softmax activations, and Cross-Entropy Loss to classify 28x28 images of clothing into 10 categories.

**To run:**
```bash
cd fashion_mnist_neural_net
cargo run --release
```

## Features
- **100% Pure Rust:** No external deep learning frameworks.
- **From Scratch:** Custom implementations of matrix operations, activation functions (Sigmoid, ReLU, Softmax), and backpropagation math.

## Prerequisites
- Rust and Cargo installed (`rustup`)
- Note: Make sure to run the projects using the `--release` flag, as debug builds lack optimizations and will cause the training loops to run very slowly.
