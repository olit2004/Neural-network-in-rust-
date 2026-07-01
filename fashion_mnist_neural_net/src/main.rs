mod dataset;
mod math;
mod network;

use crate::dataset::load_dataset;
use crate::network::Network;
use crate::math::cross_entropy_loss;

fn main() {
    let train_images_path = "../archive /train-images-idx3-ubyte";
    let train_labels_path = "../archive /train-labels-idx1-ubyte";
    let test_images_path = "../archive /t10k-images-idx3-ubyte";
    let test_labels_path = "../archive /t10k-labels-idx1-ubyte";

    println!("Loading training data...");
    let train_data = load_dataset(train_images_path, train_labels_path).expect("Failed to load train data");
    println!("Loading test data...");
    let test_data = load_dataset(test_images_path, test_labels_path).expect("Failed to load test data");

    let mut net = Network::new();
    let epochs = 20;
    let learning_rate = 0.01;

    for epoch in 1..=epochs {
        println!("\nStarting Epoch {}...", epoch);
        
        for (i, image) in train_data.images.iter().enumerate() {
            let label = train_data.labels[i];
            
            // Create one-hot target vector
            let mut target = vec![0.0; 10];
            target[label as usize] = 1.0;
            
            net.train(image, &target, learning_rate);
            
            if i > 0 && i % 15000 == 0 {
                println!("  Processed {} images...", i);
            }
        }
        
        // Evaluate on test dataset
        let mut correct = 0;
        let mut total_loss = 0.0;
        
        for (i, image) in test_data.images.iter().enumerate() {
            let label = test_data.labels[i];
            let outputs = net.forward(image);
            
            total_loss += cross_entropy_loss(&outputs, label);
            
            // Find argmax (highest probability)
            let mut predicted_label = 0;
            let mut max_prob = outputs[0];
            for j in 1..10 {
                if outputs[j] > max_prob {
                    max_prob = outputs[j];
                    predicted_label = j;
                }
            }
            
            if predicted_label == label as usize {
                correct += 1;
            }
        }
        
        let accuracy = (correct as f32 / test_data.images.len() as f32) * 100.0;
        let avg_loss = total_loss / test_data.images.len() as f32;
        println!("Epoch {} complete! Test Accuracy: {:.2}% | Test Loss: {:.4}", epoch, accuracy, avg_loss);
    }

    // Save the model weights at the end of training
    let model_path = "fashion_mnist_final_weights.bin";
    if let Err(e) = net.save(model_path) {
        println!("Failed to save model: {}", e);
    } else {
        println!("\nSaved final model weights to {}", model_path);
    }
}

