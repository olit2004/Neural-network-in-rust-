mod dataset;
mod math;
mod network;

use crate::dataset::{load_dataset, download_fashion_mnist};
use crate::network::Network;
use crate::math::cross_entropy_loss;

fn main() {
    let dataset_dir = "../archive";
    
    if let Err(e) = download_fashion_mnist(dataset_dir) {
        println!("Failed to download dataset: {}", e);
        return;
    }

    let train_images_path = format!("{}/train-images-idx3-ubyte", dataset_dir);
    let train_labels_path = format!("{}/train-labels-idx1-ubyte", dataset_dir);
    let test_images_path = format!("{}/t10k-images-idx3-ubyte", dataset_dir);
    let test_labels_path = format!("{}/t10k-labels-idx1-ubyte", dataset_dir);

    println!("Loading training data...");
    let train_data = load_dataset(&train_images_path, &train_labels_path).expect("Failed to load train data");
    println!("Loading test data...");
    let test_data = load_dataset(&test_images_path, &test_labels_path).expect("Failed to load test data");

    let mut args = std::env::args();
    let is_smoke_test = args.any(|arg| arg == "--smoke-test");

    let mut net = Network::new();
    let epochs = if is_smoke_test { 1 } else { 5};
    let learning_rate = 0.01;

    let train_subset_size = if is_smoke_test { 1000 } else { train_data.images.len() };

    let mut epoch_accuracies = Vec::new();




    for epoch in 1..=epochs {
        println!("\nStarting Epoch {}...", epoch);
        
        for (i, image) in train_data.images.iter().take(train_subset_size).enumerate() {
            let label = train_data.labels[i];
            
            // Create one-hot target vector
            let mut target = vec![0.0; 10];
            target[label as usize] = 1.0;
            
            net.train(image, &target, learning_rate);
            
            if i > 0 && i % 15000 == 0 {
                println!("  Processed {} images...", i);
            }
        }
        
        // Evaluate on train dataset (using the same subset size used for training)
        let mut train_correct = 0;
        let mut train_total_loss = 0.0;
        
        for (i, image) in train_data.images.iter().take(train_subset_size).enumerate() {
            let label = train_data.labels[i];
            let outputs = net.forward(image);
            
            train_total_loss += cross_entropy_loss(&outputs, label);
            
            let mut predicted_label = 0;
            let mut max_prob = outputs[0];
            for j in 1..10 {
                if outputs[j] > max_prob {
                    max_prob = outputs[j];
                    predicted_label = j;
                }
            }
            
            if predicted_label == label as usize {
                train_correct += 1;
            }
        }

        let train_accuracy = (train_correct as f32 / train_subset_size as f32) * 100.0;
        let train_avg_loss = train_total_loss / train_subset_size as f32;

        // Evaluate on test dataset
        let mut test_correct = 0;
        let mut test_total_loss = 0.0;
        
        for (i, image) in test_data.images.iter().enumerate() {
            let label = test_data.labels[i];
            let outputs = net.forward(image);
            
            test_total_loss += cross_entropy_loss(&outputs, label);
            
            let mut predicted_label = 0;
            let mut max_prob = outputs[0];
            for j in 1..10 {
                if outputs[j] > max_prob {
                    max_prob = outputs[j];
                    predicted_label = j;
                }
            }
            
            if predicted_label == label as usize {
                test_correct += 1;
            }
        }
        
        let test_accuracy = (test_correct as f32 / test_data.images.len() as f32) * 100.0;
        let test_avg_loss = test_total_loss / test_data.images.len() as f32;
        
        epoch_accuracies.push(test_accuracy);
        
        println!("Epoch {} complete! Train Acc: {:.2}% | Train Loss: {:.4} | Test Acc: {:.2}% | Test Loss: {:.4}", epoch, train_accuracy, train_avg_loss, test_accuracy, test_avg_loss);
    }


    
   
    
    
 
    for (i, &acc) in epoch_accuracies.iter().enumerate() {

        println!("Epoch {:02} | {:.2}%", i + 1, acc);
    }
    println!("\n");

    

    // Save the model weights at the end of training
    let model_path = "fashion_mnist_final_weights.bin";
    if let Err(e) = net.save(model_path) {
        println!("Failed to save model: {}", e);
    } else {
        println!("\nSaved final model weights to {}", model_path);
    }
}

