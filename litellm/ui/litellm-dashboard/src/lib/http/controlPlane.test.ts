import { afterEach, describe, expect, it, vi } from "vitest";
import { controlPlaneApi, discoverControlPlane } from "./controlPlane";

describe("root-mounted control plane API", () => {
  afterEach(() => vi.unstubAllGlobals());

  it.each(["", "/gateway"])("discovers and signs in with server root %j", async (rootPath) => {
    const fetch = vi
      .fn()
      .mockResolvedValueOnce(
        Response.json({
          mode: "control_plane_api",
          server_root_path: rootPath,
          control_plane_api_prefix: "",
        }),
      )
      .mockResolvedValueOnce(Response.json({ access_token: "session" }));
    vi.stubGlobal("fetch", fetch);

    const discovery = await discoverControlPlane();
    expect(discovery?.prefix).toBe(rootPath);
    await expect(controlPlaneApi(discovery!.prefix).login("admin", "password")).resolves.toEqual({
      access_token: "session",
    });
    expect(fetch).toHaveBeenLastCalledWith(`${rootPath}/auth/login`, expect.objectContaining({ method: "POST" }));
  });

  it.each([undefined, "//other.test", "/../other"])("rejects invalid advertised prefix %j", async (prefix) => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        Response.json({
          mode: "control_plane_api",
          control_plane_api_prefix: prefix,
        }),
      ),
    );
    await expect(discoverControlPlane()).rejects.toThrow("not a same-origin path");
  });
});

// Fork patch: behind a cookie-authenticated reverse proxy (an identity-aware
// proxy in front of the whole UI), a discovery request sent without cookies
// is answered by the proxy's sign-in redirect, which `redirect: "error"`
// turns into "Could not determine dashboard mode" on every dashboard page.
describe("control plane discovery behind a cookie-authenticated proxy", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("sends same-origin cookies and still refuses redirects", async () => {
    const fetch = vi.fn().mockResolvedValue(Response.json({ server_root_path: "/" }));
    vi.stubGlobal("fetch", fetch);

    await expect(discoverControlPlane()).resolves.toBeNull();
    expect(fetch).toHaveBeenCalledWith(
      "/litellm/.well-known/litellm-ui-config",
      expect.objectContaining({ credentials: "same-origin", redirect: "error" }),
    );
  });
});
