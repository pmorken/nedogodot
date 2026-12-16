extends SceneTree
## Phase 5 chunk 1: what a skinned (deforming) mesh collider costs per tick, at 5K, 20K and 50K
## triangles, with 8K cloth vertices near it (NedoGpuDiagnostics.benchmark_deforming_collider).
##   skin      linear blend skinning on the CPU, serial and on the worker pool (ms)
##   refit     the BVH refit around the tick's start and end (ms)
##   pack/up   repacking the refreshed nodes and vertices, and uploading them (ms; KB per tick)
##   planes    GPU ms per body_planes dispatch, deforming and rigid (one per substep)
##   godot --path project -s res://measure/deforming_collider.gd   (windowed: GPU)

const TRIANGLES := [5000, 20000, 50000]
const CLOTH_VERTICES := 8000

var _started := false


func _process(_delta: float) -> bool:
	if not _started:
		_started = true
		_run()
	return false


func _run() -> void:
	print(
		"triangles  skin ms  skin pool ms  refit ms  pack ms  upload ms  upload KB  planes ms  rigid ms"
	)
	for triangles in TRIANGLES:
		var r := NedoGpuDiagnostics.benchmark_deforming_collider(triangles, CLOTH_VERTICES, 30)
		if not r["ok"]:
			print("%d: %s" % [triangles, r["error"]])
			continue
		print(
			(
				"%9d  %7.3f  %12.3f  %8.3f  %7.3f  %9.3f  %9.0f  %9.3f  %8.3f"
				% [
					r["triangles"],
					r["skin_ms"],
					r["skin_parallel_ms"],
					r["refit_ms"],
					r["pack_ms"],
					r["upload_ms"],
					r["upload_bytes"] / 1024.0,
					r["planes_ms"],
					r["rigid_planes_ms"],
				]
			)
		)
	quit()
