// Copyright 2026 The jax-graft Authors
// SPDX-License-Identifier: Apache-2.0

#include "metal_pjrt/codegen/metal_kernel_compiler.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/optional_ref.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "metal_pjrt/codegen/msl_emitter.h"
#include "metal_pjrt/codegen/msl_llvm_bridge.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/codegen/kernels/ptx_custom_kernel.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/transforms/pass_pipelines.h"
#include "xla/tsl/framework/mlir/status_scoped_diagnostic_handler.h"

namespace metal_pjrt::codegen {
namespace {

// XLA writes an overwrite scatter whose indices may repeat as an
// xla.atomic_rmw whose body only yields the update. LowerTensors stores
// such an update directly for f32 and integer elements, but takes a 64-bit
// compare-and-swap loop for complex<f32> (atomic_rmw_utils.cc, TODO
// b/336367145), which Metal does not have. An overwrite reads nothing, so
// make it a plain tensor.insert, as for a scatter with unique indices: one
// aligned 8-byte float2 store. Colliding updates then never mix halves,
// as XLA assumes for its plain stores of 64-bit integer overwrites (Metal
// does not document it; tests/test_lax.py checks it under stress). The
// last writer wins, as on CUDA.
void RewriteComplexOverwrites(mlir::ModuleOp module) {
  llvm::SmallVector<xla::AtomicRMWOp> overwrites;
  module.walk([&](xla::AtomicRMWOp op) {
    auto type = mlir::cast<mlir::RankedTensorType>(op.getInput().getType());
    mlir::Block* body = op.getBody();
    if (mlir::isa<mlir::ComplexType>(type.getElementType()) &&
        body->getOperations().size() == 1 &&
        body->getTerminator()->getOperand(0).getParentBlock() != body) {
      overwrites.push_back(op);
    }
  });
  for (xla::AtomicRMWOp op : overwrites) {
    mlir::OpBuilder b(op);
    mlir::Value insert = mlir::tensor::InsertOp::create(
        b, op.getLoc(), op.getBody()->getTerminator()->getOperand(0),
        op.getInput(), op.getIndices());
    op.getResult().replaceAllUsesWith(insert);
    op.erase();
  }
}

}  // namespace

absl::StatusOr<xla::LlvmKernelSource> CompileMlirToMsl(
    const stream_executor::DeviceDescription& device,
    const xla::HloModule& hlo_module, const std::string& entry_function_name,
    int unroll_factor, xla::MlirKernelSource source) {
  // The module carries its own context (as upstream's CompileMlirToLlvm).
  mlir::OwningOpRef<mlir::ModuleOp> module = std::move(source).TakeModule();

  // Before any pass folds the thread ids away.
  const int threads_per_threadgroup =
      ThreadsPerThreadgroupFromRanges(module.get(), entry_function_name);

  RewriteComplexOverwrites(module.get());

  // Same pipeline as xla::gpu::CompileMlirToLlvm, minus PDL, with the lowering
  // stopping before SCFToControlFlow.
  mlir::PassManager pm(module->getContext());
  bool should_verify =
      hlo_module.config().debug_options().xla_gpu_llvm_verification_level() >=
      1;
#ifndef NDEBUG
  should_verify = true;
#endif
  pm.enableVerifier(should_verify);
  xla::emitters::RegisterOptimizationPasses(pm);
  xla::gpu::AddLoopTransformationPasses(pm, device, unroll_factor);
  AddMslLoweringPasses(pm, device);
  {
    tsl::StatusScopedDiagnosticHandler diagnostic_handler(module->getContext());
    (void)pm.run(module.get());
    absl::Status status = diagnostic_handler.consumeStatus();
    if (!status.ok()) {
      return absl::Status(status.code(),
                          absl::StrCat("MLIR lowering for Metal kernel '",
                                       entry_function_name,
                                       "' failed: ", status.message()));
    }
  }

  absl::StatusOr<MslKernel> kernel =
      EmitMslKernel(module.get(), entry_function_name, device,
                    threads_per_threadgroup);
  if (!kernel.ok()) return kernel.status();

  auto llvm_context = std::make_unique<llvm::LLVMContext>();
  auto llvm_module =
      std::make_unique<llvm::Module>(entry_function_name, *llvm_context);
  if (absl::Status s = EmbedMslInLlvmModule(*llvm_module, *kernel); !s.ok()) {
    return s;
  }
  return xla::LlvmKernelSource(
      llvm::orc::ThreadSafeContext(std::move(llvm_context)),
      std::move(llvm_module));
}

MetalKernelCompiler::MetalKernelCompiler(
    xla::gpu::LlvmIrCompiler llvm_compiler,
    const stream_executor::DeviceDescription& device_info,
    const xla::DebugOptions& debug_options,
    const xla::GpuTopology& gpu_topology, llvm::Triple target_triple,
    std::string data_layout, tsl::thread::ThreadPool* thread_pool)
    : thread_pool_(thread_pool),
      device_info_(device_info),
      gpu_topology_(gpu_topology),
      inner_(
          [this, llvm_compiler = std::move(llvm_compiler)](
              llvm::Module& module,
              absl::optional_ref<const xla::gpu::GpuKernelSpec> spec,
              absl::string_view kernel_fingerprint,
              const stream_executor::DeviceDescription& descr,
              const xla::DebugOptions& opts) mutable
              -> absl::StatusOr<std::vector<uint8_t>> {
            if (pre_optimization_hook()) pre_optimization_hook()(module);
            return llvm_compiler(module, spec, kernel_fingerprint, descr,
                                 opts);
          },
          device_info, debug_options, gpu_topology, std::move(target_triple),
          std::move(data_layout), /*thread_pool=*/nullptr) {}

absl::StatusOr<std::vector<uint8_t>> MetalKernelCompiler::CompileMlirImpl(
    const xla::gpu::GpuKernelSpec& spec, xla::MlirKernelSource source,
    absl::string_view fingerprint,
    xla::gpu::BorrowedMlirContext borrowed_context,
    const xla::HloModule& hlo_module, int unroll_factor) {
  // `borrowed_context` owns the MLIRContext that `source` lives in (when
  // set); keep it until the MSL is out, as CubinCustomKernelCompiler does.
  ABSL_ASSIGN_OR_RETURN(
      xla::LlvmKernelSource stub,
      CompileMlirToMsl(device_info_, hlo_module, std::string(spec.name()),
                       unroll_factor, std::move(source)));
  borrowed_context.reset();
  // inner_ has no thread pool, so the future is ready.
  return inner_.CompileToTargetBinary(std::move(stub), fingerprint, spec)
      .Await();
}

absl::StatusOr<std::unique_ptr<xla::gpu::Thunk>>
MetalKernelCompiler::CompileImpl(xla::gpu::Thunk::ThunkInfo thunk_info,
                                 xla::gpu::MlirKernelDefinition kernel_def,
                                 absl::string_view fingerprint,
                                 xla::gpu::BorrowedMlirContext borrowed_context,
                                 const xla::HloModule& hlo_module,
                                 int unroll_factor) {
  const xla::gpu::GpuKernelSpec spec = kernel_def.spec();
  ABSL_ASSIGN_OR_RETURN(
      std::vector<uint8_t> binary,
      CompileMlirImpl(spec, std::move(kernel_def).TakeSource(), fingerprint,
                      std::move(borrowed_context), hlo_module, unroll_factor));
  ABSL_ASSIGN_OR_RETURN(
      xla::gpu::CustomKernel custom_kernel,
      xla::gpu::kernel::CreateOwnedCubinCustomKernel(spec, std::move(binary)));
  return std::make_unique<xla::gpu::CustomKernelThunk>(
      std::move(thunk_info), std::move(custom_kernel), spec.kernel_arguments(),
      gpu_topology_.num_devices_per_process(), spec.use_pdl(),
      std::vector<int64_t>{}, spec.tma_metadata());
}

xla::Future<std::unique_ptr<xla::gpu::Thunk>> MetalKernelCompiler::Compile(
    xla::gpu::Thunk::ThunkInfo thunk_info,
    xla::gpu::MlirKernelDefinition kernel_def, absl::string_view fingerprint,
    xla::gpu::BorrowedMlirContext borrowed_context,
    const xla::HloModule& hlo_module, int unroll_factor) {
  if (!thread_pool_) {
    return CompileImpl(std::move(thunk_info), std::move(kernel_def),
                       fingerprint, std::move(borrowed_context), hlo_module,
                       unroll_factor);
  }
  return xla::MakeFutureOn(
      *thread_pool_->AsExecutor(),
      [this, thunk_info = std::move(thunk_info),
       kernel_def = std::move(kernel_def),
       fingerprint = std::string(fingerprint),
       borrowed_context = std::move(borrowed_context), &hlo_module,
       unroll_factor]() mutable {
        return CompileImpl(std::move(thunk_info), std::move(kernel_def),
                           fingerprint, std::move(borrowed_context),
                           hlo_module, unroll_factor);
      });
}

xla::Future<std::vector<uint8_t>> MetalKernelCompiler::CompileToTargetBinary(
    xla::gpu::MlirKernelDefinition kernel_def, absl::string_view fingerprint,
    xla::gpu::BorrowedMlirContext borrowed_context,
    const xla::HloModule& hlo_module, int unroll_factor) {
  auto run = [this, kernel_def = std::move(kernel_def),
              fingerprint = std::string(fingerprint),
              borrowed_context = std::move(borrowed_context), &hlo_module,
              unroll_factor]() mutable
      -> absl::StatusOr<std::vector<uint8_t>> {
    const xla::gpu::GpuKernelSpec spec = kernel_def.spec();
    return CompileMlirImpl(spec, std::move(kernel_def).TakeSource(),
                           fingerprint, std::move(borrowed_context),
                           hlo_module, unroll_factor);
  };
  if (!thread_pool_) return run();
  return xla::MakeFutureOn(*thread_pool_->AsExecutor(), std::move(run));
}

xla::Future<xla::gpu::TritonWrapperResult>
MetalKernelCompiler::CompileTritonToLlvm(
    absl::string_view kernel_name, const xla::HloModule& hlo_module,
    const stream_executor::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    const llvm::Triple& target_triple, const std::string& data_layout,
    xla::gpu::TritonKernelSource triton_source,
    xla::gpu::BorrowedMlirContext borrowed_context, bool is_xla_fusion) {
  return inner_.CompileTritonToLlvm(
      kernel_name, hlo_module, device_info, block_level_parameters,
      target_triple, data_layout, std::move(triton_source),
      std::move(borrowed_context), is_xla_fusion);
}

xla::Future<std::vector<uint8_t>> MetalKernelCompiler::CompileToTargetBinary(
    xla::LlvmKernelSource kernel_source, absl::string_view fingerprint,
    std::optional<xla::gpu::GpuKernelSpec> kernel_spec) {
  return inner_.CompileToTargetBinary(std::move(kernel_source), fingerprint,
                                      std::move(kernel_spec));
}

}  // namespace metal_pjrt::codegen
