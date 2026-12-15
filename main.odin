package main
import "core:fmt"
import "core:math"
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
		W[i] = random()
	}
	return {w = W, b = random()}
}

forward_perceptron :: proc($N: int, perceptron: Perceptron(N), x: [N]f32) -> f32 {
	y_pred: f32 = 0
	for i in 0 ..< N {
		y_pred += x[i] * perceptron.w[i]
	}
	y_pred += perceptron.b
	return sigmoid(y_pred)
}

sigmoid :: proc(x: f32) -> f32 {
	return 1 / (1 + math.exp(-x))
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
		x[i] = random()
	}
	return x
}

random :: proc() -> f32 {
	return rand.float32_range(-10, 10)
}

generate_random_batch :: proc($N: int, $S: int) -> [S][N]f32 {
	X := [S][N]f32{}
	for i in 0 ..< S {
		X[i] = generate_random_data(N)
	}
	return X
}

label_random_batch :: proc($N: int, $S: int, X: [S][N]f32) -> [S]int {
	Y := [S]int{}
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

get_score :: proc($S: int, Y_classes_pred: [S]int, Y: [S]int) -> f32 {
	same: int = 0
	for i in 0 ..< S {
		if Y_classes_pred[i] == Y[i] {
			same += 1
		}
	}
	return (f32)(same) / (f32)(S)
}

get_classes :: proc($S: int, Y_pred: [S]f32) -> [S]int {
	Y_pred_calsses := [S]int{}
	for i in 0 ..< S {
		if Y_pred[i] < 0.5 {
			Y_pred_calsses[i] = 0
		} else {
			Y_pred_calsses[i] = 1
		}
	}
	return Y_pred_calsses
}

get_errors :: proc($S: int, Y_pred: [S]f32, Y: [S]int) -> [S]f32 {
	errors := [S]f32{}
	for i in 0 ..< S {
		errors[i] = abs(Y_pred[i] - (f32)(Y[i]))
	}
	return errors
}


perceptron_exec :: proc() {
	N :: 2
	S :: 200
	perceptron := make_perceptron(N)
	X := generate_random_batch(N, S)
	Y := label_random_batch(N, S, X)
	Y_pred := forward_batch_perceptron(N, S, perceptron, X)
	Y_pred_classes := get_classes(S, Y_pred)
	score := get_score(S, Y_pred_classes, Y)
	errors := get_errors(S, Y_pred, Y)
}
