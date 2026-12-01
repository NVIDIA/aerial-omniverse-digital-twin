/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Thin UCX server wrapper for Python (loaded via ctypes).
 * Wire-compatible with the C++ client's raw UCP endpoint.
 */

#include <ucp/api/ucp.h>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <arpa/inet.h>

extern "C" {

static ucp_context_h g_ctx = NULL;
static ucp_worker_h g_worker = NULL;
static ucp_listener_h g_listener = NULL;
static std::atomic<ucp_ep_h> g_client_ep{nullptr};
static int g_port = 0;
static std::atomic<int> g_last_ep_status{
    0}; // 0=none, 1=client_disconnected, 2=error

static void err_handler(void *arg, ucp_ep_h ep, ucs_status_t status) {
  g_client_ep.store(nullptr);
  if (status == UCS_ERR_CONNECTION_RESET) {
    g_last_ep_status.store(1);
  } else {
    g_last_ep_status.store(2);
    fprintf(stderr, "UCX server endpoint error: %s\n",
            ucs_status_string(status));
  }
}

int ucx_server_poll_event(void) { return g_last_ep_status.exchange(0); }

static void conn_handler(ucp_conn_request_h conn_request, void *arg) {
  ucp_ep_params_t ep_params;
  memset(&ep_params, 0, sizeof(ep_params));
  ep_params.field_mask = UCP_EP_PARAM_FIELD_CONN_REQUEST |
                         UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
                         UCP_EP_PARAM_FIELD_ERR_HANDLER;
  ep_params.conn_request = conn_request;
  ep_params.err_mode = UCP_ERR_HANDLING_MODE_PEER;
  ep_params.err_handler.cb = err_handler;
  ep_params.err_handler.arg = NULL;

  ucp_ep_h ep = nullptr;
  ucs_status_t st = ucp_ep_create(g_worker, &ep_params, &ep);
  if (st != UCS_OK) {
    fprintf(stderr, "UCX: failed to accept connection: %s\n",
            ucs_status_string(st));
    ep = nullptr;
  }
  g_client_ep.store(ep);
}

int ucx_server_start(const char *bind_addr, int port) {
  ucp_params_t params;
  memset(&params, 0, sizeof(params));
  params.field_mask = UCP_PARAM_FIELD_FEATURES;
  params.features = UCP_FEATURE_TAG;

  ucs_status_t st = ucp_init(&params, NULL, &g_ctx);
  if (st != UCS_OK)
    return -1;

  ucp_worker_params_t worker_params;
  memset(&worker_params, 0, sizeof(worker_params));
  worker_params.field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
  worker_params.thread_mode = UCS_THREAD_MODE_MULTI;

  st = ucp_worker_create(g_ctx, &worker_params, &g_worker);
  if (st != UCS_OK) {
    ucp_cleanup(g_ctx);
    g_ctx = NULL;
    return -2;
  }

  struct sockaddr_in addr;
  memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  inet_pton(AF_INET, bind_addr, &addr.sin_addr);

  ucp_listener_params_t listener_params;
  memset(&listener_params, 0, sizeof(listener_params));
  listener_params.field_mask = UCP_LISTENER_PARAM_FIELD_SOCK_ADDR |
                               UCP_LISTENER_PARAM_FIELD_CONN_HANDLER;
  listener_params.sockaddr.addr = (struct sockaddr *)&addr;
  listener_params.sockaddr.addrlen = sizeof(addr);
  listener_params.conn_handler.cb = conn_handler;
  listener_params.conn_handler.arg = NULL;

  st = ucp_listener_create(g_worker, &listener_params, &g_listener);
  if (st != UCS_OK) {
    ucp_worker_destroy(g_worker);
    g_worker = NULL;
    ucp_cleanup(g_ctx);
    g_ctx = NULL;
    return -3;
  }

  /* Query actual port */
  ucp_listener_attr_t attr;
  attr.field_mask = UCP_LISTENER_ATTR_FIELD_SOCKADDR;
  st = ucp_listener_query(g_listener, &attr);
  if (st == UCS_OK) {
    struct sockaddr_in *bound = (struct sockaddr_in *)&attr.sockaddr;
    g_port = ntohs(bound->sin_port);
  }

  return 0;
}

int ucx_server_get_port(void) { return g_port; }

void ucx_server_progress(void) {
  if (g_worker) {
    ucp_worker_progress(g_worker);
  }
}

int ucx_server_has_client(void) { return g_client_ep.load() != nullptr; }

static void send_cb(void *request, ucs_status_t status, void *user_data) {
  (void)request;
  (void)status;
  (void)user_data;
}

int ucx_server_tag_send(uint64_t gpu_ptr, size_t nbytes, uint64_t tag) {
  ucp_ep_h ep = g_client_ep.load();
  if (!ep)
    return -1;

  ucp_request_param_t param;
  memset(&param, 0, sizeof(param));
  param.op_attr_mask =
      UCP_OP_ATTR_FIELD_CALLBACK | UCP_OP_ATTR_FIELD_MEMORY_TYPE;
  param.cb.send = send_cb;
  param.memory_type = UCS_MEMORY_TYPE_CUDA;

  ucs_status_ptr_t request =
      ucp_tag_send_nbx(ep, (void *)gpu_ptr, nbytes, tag, &param);

  if (request == NULL)
    return 0; /* immediate */
  if (UCS_PTR_IS_ERR(request))
    return -2;

  /* Block until send completes. GPU memory staging (cuda_copy) runs on
     this thread (the gRPC handler), which has a valid CUDA context. */
  while (ucp_request_check_status(request) == UCS_INPROGRESS) {
    ucp_worker_progress(g_worker);
  }
  ucs_status_t status = ucp_request_check_status(request);
  ucp_request_free(request);
  return (status == UCS_OK) ? 0 : -3;
}

void ucx_server_stop(void) {
  ucp_ep_h ep = g_client_ep.exchange(nullptr);
  if (ep) {
    ucp_request_param_t close_param;
    memset(&close_param, 0, sizeof(close_param));
    close_param.op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS;
    close_param.flags = UCP_EP_CLOSE_FLAG_FORCE;
    ucs_status_ptr_t close_req = ucp_ep_close_nbx(ep, &close_param);
    if (close_req != NULL && !UCS_PTR_IS_ERR(close_req)) {
      while (ucp_request_check_status(close_req) == UCS_INPROGRESS) {
        ucp_worker_progress(g_worker);
      }
      ucp_request_free(close_req);
    }
  }
  if (g_listener) {
    ucp_listener_destroy(g_listener);
    g_listener = NULL;
  }
  if (g_worker) {
    ucp_worker_destroy(g_worker);
    g_worker = NULL;
  }
  if (g_ctx) {
    ucp_cleanup(g_ctx);
    g_ctx = NULL;
  }
}

} // extern "C"
