package main
import "core:fmt"
import "core:math/rand"

main :: proc() {
	perceptron_exec()
}

Perceptron :: struct($N: int) {
	w: [N]f32,
	b: f32,
}

// W.X + b
make_perceptron :: proc($N: int) -> Perceptron(N) {
	W := [N]f32{}
	for i in 0 ..< N {
		W[i] = rand.float32()
	}
	return {w = W, b = rand.float32()}
}

forward_perceptron :: proc($N: int, perceptron: Perceptron(N), x: [N]f32) -> f32 {
	y_pred: f32 = 0
	for i in 0 ..< N {
		y_pred += x[i] * perceptron.w[i]
	}
	y_pred += perceptron.b
	return y_pred
}

forward_batch_perceptron :: proc(
	$N: int,
	$S: int,
	perceptron: Perceptron(N),
	X: [S][N]f32,
) -> [S]f32 {
	Y_pred := [S]f32{}
	for i in 0 ..< S {
		Y_pred[i] = forward_perceptron(N, perceptron, X[i])
	}
	return Y_pred
}

generate_random_data :: proc($N: int) -> [N]f32 {
	x := [N]f32{}
	for i in 0 ..< N {
		x[i] = rand.float32()
	}
	return x
}

generate_random_batch :: proc($N: int, $S: int) -> [S][N]f32 {
	X := [S][N]f32{}
	for i in 0 ..< S {
		X[i] = generate_random_data(N)
	}
	return X
}

label_random_batch :: proc($N: int, $S: int, X: [S][N]f32) -> [S]f32 {
	Y := [S]f32{}
	for i in 0 ..< S {
		positive := true
		for j in 0 ..< N {
			positive &= X[i][j] < 0
		}
		if positive {
			Y[i] = 1
		} else {
			Y[i] = 0
		}
	}
	return Y
}


perceptron_exec :: proc() {
	N :: 2
	S :: 200
	perceptron := make_perceptron(N)
	X := generate_random_batch(N, S)
	Y := label_random_batch(N, S, X)
	Y_pred := forward_batch_perceptron(N, S, perceptron, X)
}
