import os
import mlflow

_PATCHED = False

def enable_amsc_x_api_key(env_name="AMSC_MLFLOW_API_KEY"):
    global _PATCHED
    if _PATCHED:
        return

    import mlflow.utils.rest_utils as rest_utils
    api_key = os.environ.get(env_name)
    if not api_key:
        return

    _orig = rest_utils.http_request

    def patched(host_creds, endpoint, method, *args, **kwargs):
        headers = dict(kwargs.get("headers") or kwargs.get("extra_headers") or {})
        headers["X-Api-Key"] = api_key
        if "headers" in kwargs and kwargs["headers"] is not None:
            kwargs["headers"] = headers
        else:
            kwargs["extra_headers"] = headers
        return _orig(host_creds, endpoint, method, *args, **kwargs)

    rest_utils.http_request = patched
    _PATCHED = True
