#include "register_types.h"

#include <gdextension_interface.h>

#include <godot_cpp/core/class_db.hpp>
#include <godot_cpp/core/defs.hpp>
#include <godot_cpp/godot.hpp>

#include "gpu_cloth_backend.h"
#include "nedo_cloth_3d.h"
#include "nedo_deformable_3d.h"
#include "nedo_diagnostics.h"
#include "nedo_gpu_dat_demo.h"
#include "nedo_gpu_diagnostics.h"
#include "nedo_grabber.h"
#include "nedo_skinned_collider_3d.h"
#include "nedo_soft_body_3d.h"
#include "nedo_tet_demo.h"

using namespace godot;

void initialize_nedogodot_module(ModuleInitializationLevel p_level) {
  if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
    return;
  }
  GDREGISTER_CLASS(NedoDiagnostics);
  GDREGISTER_ABSTRACT_CLASS(NedoDeformable3D);
  GDREGISTER_CLASS(NedoCloth3D);
  GDREGISTER_CLASS(NedoTetMesh);
  GDREGISTER_CLASS(NedoSoftBody3D);
  GDREGISTER_CLASS(NedoGpuDiagnostics);
  GDREGISTER_CLASS(NedoGpuDatDemo);
  GDREGISTER_CLASS(NedoTetDemo);
  GDREGISTER_CLASS(NedoGrabber);
  GDREGISTER_CLASS(NedoSkinnedCollider3D);
}

void uninitialize_nedogodot_module(ModuleInitializationLevel p_level) {
  if (p_level != MODULE_INITIALIZATION_LEVEL_SCENE) {
    return;
  }
  release_shared_gpu_resources();
}

extern "C" {
GDExtensionBool GDE_EXPORT nedogodot_library_init(GDExtensionInterfaceGetProcAddress p_get_proc_address,
                                                  GDExtensionClassLibraryPtr p_library,
                                                  GDExtensionInitialization *r_initialization) {
  godot::GDExtensionBinding::InitObject init_obj(p_get_proc_address, p_library, r_initialization);
  init_obj.register_initializer(initialize_nedogodot_module);
  init_obj.register_terminator(uninitialize_nedogodot_module);
  init_obj.set_minimum_library_initialization_level(MODULE_INITIALIZATION_LEVEL_SCENE);
  return init_obj.init();
}
}
