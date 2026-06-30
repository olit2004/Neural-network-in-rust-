mod dataset;

use crate::dataset::load_dataset;

fn main() {
    let train_images_path = "../archive /train-images-idx3-ubyte";
    let train_labels_path = "../archive /train-labels-idx1-ubyte";

    println!("Loading training data...");
    match load_dataset(train_images_path, train_labels_path) {
        Ok(train_data) => {
            println!("Successfully loaded dataset!");
            println!("Number of images: {}", train_data.images.len());
            println!("Number of labels: {}", train_data.labels.len());
            println!("Image size: {} pixels", train_data.images[0].len());
            println!("First image label: {}", train_data.labels[0]);
        }
        Err(e) => {
            eprintln!("Failed to load dataset: {}", e);
        }
    }
}

