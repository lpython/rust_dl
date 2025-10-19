use nalgebra::{DMatrix, DVector, Scalar};
use rand::seq::SliceRandom;
use rand::thread_rng;

use std::io::prelude::*;
use std::io::BufReader;
use std::fs::File;
use std::str::FromStr;

fn parse_csv<N, R>(input: R) -> Result<DMatrix<N>, Box<dyn std::error::Error>>
  where N: FromStr + Scalar,
        N::Err: std::error::Error,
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

  // Construct a `DMatrix` from the data in the vector.
  Ok(DMatrix::from_row_slice(rows, cols, &data[..]))
}

fn train_test_split(
    x: &DMatrix<f64>,
    y: &DVector<f64>,
    test_size: f64,
) -> (DMatrix<f64>, DMatrix<f64>, DVector<f64>, DVector<f64>) {
    let n_samples = x.nrows();
    let n_test = (n_samples as f64 * test_size) as usize;
    let n_train = n_samples - n_test;

    // Create indices and shuffle them
    let mut indices: Vec<usize> = (0..n_samples).collect();
    indices.shuffle(&mut thread_rng());

    // Split indices
    let train_indices = &indices[..n_train];
    let test_indices = &indices[n_train..];

    // Create train and test matrices
    let x_train = DMatrix::from_rows(
        &train_indices.iter().map(|&i| x.row(i)).collect::<Vec<_>>()
    );
    let x_test = DMatrix::from_rows(
        &test_indices.iter().map(|&i| x.row(i)).collect::<Vec<_>>()
    );
    let y_train = DVector::from_iterator(
        n_train,
        train_indices.iter().map(|&i| y[i])
    );
    let y_test = DVector::from_iterator(
        n_test,
        test_indices.iter().map(|&i| y[i])
    );

    (x_train, x_test, y_train, y_test)
}

fn mean_absolute_error(y_true: &DVector<f64>, y_pred: &DVector<f64>) -> f64 {
    (y_true - y_pred).abs().mean()
}

fn main() {
    let file = File::open("boston.csv").unwrap();
    let bos: DMatrix<f64> = parse_csv(BufReader::new(file)).unwrap();
    println!("{}", bos.view_range(0..5, ..));

    let x = bos.view_range(.., 0..13).into_owned();
    let y = bos.column(13).into_owned();

    let (x_train, x_test, y_train, y_test) = train_test_split(&x, &y, 0.2);

    let a = x_train.clone().insert_column(13, 1.0);
    let b = &y_train;

    // np.linalg.inv(A.T.dot(A)).dot(A.T).dot(b)
    let x = (a.transpose() * &a).try_inverse().unwrap() * &a.transpose() * b;
    let coeff = x.view_range(0..13, 0..1);
    let intercept = x[(13, 0)];

    println!("coeff: {}, intercept: {}", coeff, intercept);

    // Q, R = np.linalg.qr(A)
    let qr = a.qr();
    let (q, r) = (qr.q().transpose(), qr.r());
    let x = r.try_inverse().unwrap() * &q * b;
    let coeff = x.view_range(0..13, 0..1);
    let intercept = x[(13, 0)];

    println!("coeff: {}, intercept: {}", coeff, intercept);

    let y_hat = &x_test * &coeff + DVector::from_element(x_test.nrows(), intercept);

    println!("mae: {}", mean_absolute_error(&y_test, &y_hat));  
}
