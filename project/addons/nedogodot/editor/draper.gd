@tool
class_name NedoDraper
extends RefCounted
## Drapes bodies: steps them together in real time (NedoDeformable3D.simulate_bodies, each solver
## once) until they come to rest (all asleep), `max_time` seconds of simulation pass or stop() is
## called. keep() then makes where they are their starting shape (initial_positions), and revert()
## puts them back at the one they had. The editor plugin's Drape tool runs one on the edited
## scene's bodies; it needs no editor, so the tests drive it directly.

## At most this many solver steps per call of step(): a slow drape runs slower than real time
## rather than ever further behind.
const MAX_STEPS_PER_CALL := 10

var bodies: Array[NedoDeformable3D] = []
var max_time := 30.0
## Extra damping (per second, NedoDeformable3D.set_extra_damping) while draping: only where the
## bodies come to rest matters, and a swaying skirt takes 50 s to rest undamped, 6 s at 1.
var damping := 1.0
## Simulated seconds since start().
var elapsed := 0.0
var running := false
## Whether the last drape ended with every body asleep.
var resting := false
var error := ""
var _unspent := 0.0


## Starts draping `targets` from their starting shapes. False (with `error`) if there are none.
func start(targets: Array) -> bool:
	bodies.clear()
	for body in targets:
		if body is NedoDeformable3D:
			bodies.append(body)
	error = "" if not bodies.is_empty() else "nothing to drape"
	for body in bodies:
		body.stop_simulation()
		body.set_extra_damping(damping)
	elapsed = 0.0
	_unspent = 0.0
	resting = false
	running = not bodies.is_empty()
	return running


## Advances the drape by `delta` seconds of real time; returns whether it is still running.
func step(delta: float) -> bool:
	if not running:
		return false
	var dt := bodies[0].time_step
	_unspent += delta
	var count := mini(int(_unspent / dt), MAX_STEPS_PER_CALL)
	_unspent = minf(_unspent - count * dt, dt)
	if count == 0:
		return true
	if not NedoDeformable3D.simulate_bodies(bodies, count):
		for body in bodies:
			if body.get_last_error() != "":
				error = body.get_last_error()
				break
		if error == "":
			error = "the bodies could not be simulated"
		running = false
		return false
	elapsed += count * dt
	resting = bodies.all(func(body: NedoDeformable3D) -> bool: return body.is_sleeping())
	running = not resting and elapsed < max_time
	return running


## Stops stepping; the bodies stay where they are until keep() or revert().
func stop() -> void:
	running = false


## The bodies' simulated vertices now, node-local (what keep() would store).
func current_shapes() -> Array[PackedVector3Array]:
	var out: Array[PackedVector3Array] = []
	for body in bodies:
		var to_local := body.global_transform.affine_inverse()
		var shape := PackedVector3Array()
		for p in body.get_simulated_positions():
			shape.push_back(to_local * p)
		out.append(shape)
	return out


## Makes where the bodies are their starting shape and ends the drape. With an
## EditorUndoRedoManager (`undo_redo`) as one undoable action, else set directly.
func keep(undo_redo: Object = null) -> void:
	running = false
	var shapes := current_shapes()
	if undo_redo != null:
		undo_redo.create_action("Keep drape")
		for i in bodies.size():
			if shapes[i].is_empty():
				continue
			undo_redo.add_do_property(bodies[i], "initial_positions", shapes[i])
			undo_redo.add_undo_property(bodies[i], "initial_positions", bodies[i].initial_positions)
		undo_redo.commit_action()
	else:
		for i in bodies.size():
			if not shapes[i].is_empty():
				bodies[i].initial_positions = shapes[i]
	_end()


## Ends the drape and puts the bodies back at their starting shapes.
func revert() -> void:
	running = false
	_end()


func _end() -> void:
	for body in bodies:
		if is_instance_valid(body):
			body.set_extra_damping(0.0)
			body.stop_simulation()
