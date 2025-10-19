use ndarray::{Array2, Axis};
use ndarray_inverse::Inverse;

use smartcore::model_selection::train_test_split;
use smartcore::metrics::mean_absolute_error;

use std::io::prelude::*;
use std::io::BufReader;
use std::fs::File;
use std::str::FromStr;

fn parse_csv<N, R>(input: R) -> Result<Array2<N>, Box<dyn std::error::Error>>
  where N: FromStr + Clone,
        N::Err: std::error::Error + 'static,
        R: BufRead
{
  // initialize an empty vector to fill with numbers
  let mut data = Vec::new();

  // initialize the number of rows to zero; we'll increment this
  // every time we encounter a newline in the input
  let mut rows = 0;

  // for each line in the input,
  for line in input.lines() {
    // increment the number of rows
    rows += 1;
    // iterate over the items in the row, separated by commas
    for datum in line?.split_terminator(",") {
      // trim the whitespace from the item, parse it, and push it to
      // the data array
      data.push(N::from_str(datum.trim())?);
    }
  }

  // The number of items divided by the number of rows equals the
  // number of columns.
  let cols = data.len() / rows;

  // Construct an `Array2` from the data in the vector.
  Ok(Array2::from_shape_vec((rows, cols), data)?)
}

fn main() {
    let file = File::open("boston.csv").unwrap();
    let bos: Array2<f64> = parse_csv(BufReader::new(file)).unwrap();
    println!("{}", bos.slice(ndarray::s![0..5, ..]));

    let x = bos.slice(ndarray::s![.., 0..13]).to_owned();
    let y = bos.column(13).to_owned();

    let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, 0.2, true, None);

    // Add a column of ones for the intercept term
    let ones = Array2::ones((x_train.nrows(), 1));
    let a = ndarray::concatenate![Axis(1), x_train.clone(), ones];
    let b = y_train.clone().insert_axis(Axis(1));

    // np.linalg.inv(A.T.dot(A)).dot(A.T).dot(b)
    // Solve using normal equation: (A^T * A)^(-1) * A^T * b
    let ata = a.t().dot(&a);
    let ata_inv = ata.inv().expect("Matrix inversion failed");
    let x = ata_inv.dot(&a.t()).dot(&b);

    let coeff = x.slice(ndarray::s![0..13, ..]);
    let intercept = x[(13, 0)];

    println!("coeff: {}, intercept: {}", coeff, intercept);

    // Make predictions
    let y_hat = x_test.dot(&coeff).mapv(|v| v + intercept);

    println!("mae: {}", mean_absolute_error(&y_test.to_vec(), &y_hat.column(0).to_vec()));
}
