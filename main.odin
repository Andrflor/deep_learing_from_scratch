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

learn_batch :: proc(
	$N: int,
	$S: int,
	rate: f32,
	X: [S][N]f32,
	Y: [S]int,
	perceptron: ^Perceptron(N),
) {
	Y_pred := forward_perceptron_batch(N, S, perceptron, X)
	for i in 0 ..< S {
		perceptron.w += X[i] * rate * (f32(Y[i]) - Y_pred[i]) / f32(S)
		perceptron.b += rate * (f32(Y[i]) - Y_pred[i]) / f32(S)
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

tanh :: proc(x: f32) -> f32 {
	eplus := math.exp(x)
	eminus := math.exp(-x)
	return (eplus - eminus) / (eplus + eminus)
}

tanh_derivate :: proc(x: f32) -> f32 {
	eplus := math.exp(x)
	eminus := math.exp(-x)
	return 4 / math.pow(eplus - eminus, 2)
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
	errors := [S]f32{}
	for i in 0 ..< S {
		errors[i] = math.abs(Y_pred[i] - f32(Y[i]))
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

	perceptron := make_perceptron(N)

	X := generate_random_batch(N, S)
	Y := label_random_batch(N, S, X)

	input_layer := make_layer(2, 5)
	hidden_layer := make_layer(5, 5)
	output_layer := make_layer(5, 1)

	score := check_score(N, S, &perceptron, X, Y)
	fmt.println(score)
	learn(N, S, 100, 20, X, Y, &perceptron)
}
