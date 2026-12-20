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


Layer :: struct($In: int, $Out: int) {
	l: [Out]Perceptron(In),
}

Mlp :: struct {}


make_layer :: proc($In: int, $Out: int) -> Layer(In, Out) {
	l := [Out]Perceptron(In){}
	for i in 0 ..< Out {
		l[i] = make_perceptron(In)
	}
	return {l = l}
}

make_mlp :: proc($N: int, conf: [N]int) {
}

// W.X + b
make_perceptron :: proc($N: int) -> Perceptron(N) {
	W := [N]f32{}
	for i in 0 ..< N {
		W[i] = random()
	}
	return {w = W, b = random()}
}

forward_perceptron :: proc($N: int, perceptron: ^Perceptron(N), x: [N]f32) -> f32 {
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

sigmoid_gradient :: proc($N: int, x: [N]f32, perceptron: Perceptron(N)) -> [N]f32 {
	forward := forward_perceptron(N, perceptron, x)
	derivate := forward * (1 - forward)
	gradient := [N]f32{}
	for i in 0 ..< N {
		gradient[i] = x[i] * derivate
	}
	return gradient
}

sigmoid_gradient_batch :: proc($N: int, $S: int, X: [S][N]f32, forward: [S]f32) -> [S][N]f32 {
	derivate := forward * (1 - forward)
	gradient := [S][N]f32{}
	for i in 0 ..< S {
		gradient[i] = X[i] * derivate[i]
	}
	return gradient
}

learn_batch :: proc(
	$N: int,
	$S: int,
	rate: f32,
	X: [S][N]f32,
	Y: [S]int,
	perceptron: ^Perceptron(N),
) {
	forward := forward_perceptron_batch(N, S, perceptron, X)
	error_delta := ([S]f32)(Y) - forward
	w_learning := (sigmoid_gradient_batch(N, S, X, forward)) * rate
	for i in 0 ..< S {
		for j in 0 ..< N {
			w_learning[i][j] *= error_delta[i]
		}
	}
	b_learning := error_delta * forward * (1 - forward) * rate
	for i in 0 ..< S {
		perceptron.w += w_learning[i] / f32(S)
		perceptron.b += b_learning[i] / f32(S)
	}
}

learn :: proc(
	$N: int,
	$S: int,
	rate: f32,
	epoch: int,
	X: [S][N]f32,
	Y: [S]int,
	perceptron: ^Perceptron(N),
) {
	for i in 0 ..< epoch {
		learn_batch(N, S, rate, X, Y, perceptron)
		score := check_score(N, S, perceptron, X, Y)
		fmt.printfln("epoch %d: %f", i, score)
	}
}


forward_perceptron_batch :: proc(
	$N: int,
	$S: int,
	perceptron: ^Perceptron(N),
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
	return rand.float32_range(-1, 1)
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
		s: f32 = 0
		for j in 0 ..< N do s += X[i][j]
		Y[i] = 1 if s < 0 else 0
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
	errors := Y_pred - ([S]f32)(Y)
	for i in 0 ..< S {
		errors[i] = math.abs(y_pred - y)
	}
	return errors
}

check_score :: proc($N: int, $S: int, perceptron: ^Perceptron(N), X: [S][N]f32, Y: [S]int) -> f32 {
	Y_pred := forward_perceptron_batch(N, S, perceptron, X)
	Y_pred_classes := get_classes(S, Y_pred)
	score := get_score(S, Y_pred_classes, Y)
	return score
}


perceptron_exec :: proc() {
	N :: 2
	S :: 200

	input_layer := make_layer(2, 5)
	hidden_layer := make_layer(5, 5)
	output_layer := make_layer(5, 1)

	perceptron := make_perceptron(N)
	X := generate_random_batch(N, S)
	Y := label_random_batch(N, S, X)
	score := check_score(N, S, &perceptron, X, Y)
	fmt.println(score)
	learn(N, S, 100, 20, X, Y, &perceptron)
}
