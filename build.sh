#!/bin/bash
# sub2api 透传补丁构建脚本
# 用法: ./build.sh [tag]

set -e

TAG=${1:-patched-v22}
IMAGE_NAME="sub2api:${TAG}"

# 获取原始源码（如果需要）
if [ ! -d "backend.orig" ]; then
    echo "请先克隆 sub2api 原始仓库:"
    echo "  git clone https://github.com/Wei-Shaw/sub2api.git backend.orig"
    exit 1
fi

echo "=== 构建 sub2api ${TAG} ==="

# 复制修改的文件
echo "复制修改的文件..."
cp backend/internal/handler/endpoint.go backend.orig/backend/internal/handler/
cp backend/internal/service/openai_gateway_service.go backend.orig/backend/internal/service/
cp backend/internal/service/openai_gateway_chat_completions.go backend.orig/backend/internal/service/
cp backend/internal/service/openai_gateway_responses_passthrough.go backend.orig/backend/internal/service/
cp backend/internal/service/ops_upstream_context.go backend.orig/backend/internal/service/
cp backend/internal/pkg/apicompat/chatcompletions_to_responses_response.go backend.orig/backend/internal/pkg/apicompat/
cp backend/internal/pkg/apicompat/responses_request_to_chatcompletions.go backend.orig/backend/internal/pkg/apicompat/
cp backend/internal/pkg/apicompat/types.go backend.orig/backend/internal/pkg/apicompat/

# 构建 Docker 镜像
echo "构建 Docker 镜像..."
cd backend.orig
docker build -t ${IMAGE_NAME} -f Dockerfile .
cd ..

echo ""
echo "=== 构建完成 ==="
echo "镜像: ${IMAGE_NAME}"
echo ""
echo "标记为最新版本:"
echo "  docker tag ${IMAGE_NAME} weishaw/sub2api:latest"
echo ""
echo "导出镜像:"
echo "  docker save ${IMAGE_NAME} | gzip > sub2api-${TAG}.tar.gz"
