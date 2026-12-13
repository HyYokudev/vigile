package com.neuropulse.vigile;

import android.Manifest;
import android.annotation.SuppressLint;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Bundle;
import android.webkit.PermissionRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import androidx.activity.EdgeToEdge;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.core.content.ContextCompat;
import com.getcapacitor.BridgeActivity;
import com.getcapacitor.BridgeWebChromeClient;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

public class MainActivity extends BridgeActivity {

    private final List<PermissionRequest> pendingWebPermissionRequests = new ArrayList<>();
    private boolean mediaPermissionPromptInFlight = false;

    private final ActivityResultLauncher<String[]> mediaPermissionLauncher =
        registerForActivityResult(
            new ActivityResultContracts.RequestMultiplePermissions(),
            this::handleRuntimeMediaPermissionResult
        );

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        configureWebViewForSensorsAndMixedContent();
        requestStartupMediaPermissionsIfNeeded();
    }

    @Override
    public void onDestroy() {
        synchronized (pendingWebPermissionRequests) {
            for (PermissionRequest pending : pendingWebPermissionRequests) {
                try {
                    pending.deny();
                } catch (IllegalStateException ignored) {
                    // Request may already be closed
                }
            }
            pendingWebPermissionRequests.clear();
        }
        super.onDestroy();
    }

    @SuppressLint("SetJavaScriptEnabled")
    private void configureWebViewForSensorsAndMixedContent() {
        if (this.bridge == null || this.bridge.getWebView() == null) {
            return;
        }

        WebView webView = this.bridge.getWebView();
        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE);

        webView.setWebChromeClient(new VigileWebChromeClient(this.bridge));
    }

    private void requestStartupMediaPermissionsIfNeeded() {
        List<String> missing = new ArrayList<>();
        if (!hasPermission(Manifest.permission.CAMERA)) {
            missing.add(Manifest.permission.CAMERA);
        }
        if (!hasPermission(Manifest.permission.RECORD_AUDIO)) {
            missing.add(Manifest.permission.RECORD_AUDIO);
        }
        if (!missing.isEmpty() && !mediaPermissionPromptInFlight) {
            mediaPermissionPromptInFlight = true;
            mediaPermissionLauncher.launch(missing.toArray(new String[0]));
        }
    }

    private boolean hasPermission(String permission) {
        return (
            ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED
        );
    }

    private boolean isTrustedWebOrigin(Uri origin) {
        if (origin == null) {
            return false;
        }
        String scheme = origin.getScheme();
        String host = origin.getHost();
        if (scheme == null || host == null) {
            return false;
        }
        boolean localHost = "localhost".equalsIgnoreCase(host) || "127.0.0.1".equals(host);
        boolean localScheme =
            "http".equalsIgnoreCase(scheme) ||
            "https".equalsIgnoreCase(scheme) ||
            "capacitor".equalsIgnoreCase(scheme);
        return localHost && localScheme;
    }

    private void handleRuntimeMediaPermissionResult(Map<String, Boolean> ignoredResults) {
        mediaPermissionPromptInFlight = false;
        List<PermissionRequest> toResolve;
        synchronized (pendingWebPermissionRequests) {
            toResolve = new ArrayList<>(pendingWebPermissionRequests);
            pendingWebPermissionRequests.clear();
        }
        for (PermissionRequest request : toResolve) {
            resolveWebPermissionRequestIfPossible(request);
        }
    }

    private void resolveWebPermissionRequestIfPossible(PermissionRequest request) {
        String[] requested = request.getResources();
        if (requested == null || requested.length == 0) {
            request.deny();
            return;
        }

        List<String> grantedResources = new ArrayList<>();
        for (String resource : requested) {
            if (PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(resource)) {
                if (hasPermission(Manifest.permission.CAMERA)) {
                    grantedResources.add(resource);
                }
            } else if (PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(resource)) {
                if (hasPermission(Manifest.permission.RECORD_AUDIO)) {
                    grantedResources.add(resource);
                }
            } else {
                grantedResources.add(resource);
            }
        }

        runOnUiThread(() -> {
            try {
                if (!grantedResources.isEmpty()) {
                    request.grant(grantedResources.toArray(new String[0]));
                } else {
                    request.deny();
                }
            } catch (IllegalStateException ignored) {
                // Ignore if WebView already released this PermissionRequest
            }
        });
    }

    private final class VigileWebChromeClient extends BridgeWebChromeClient {

        VigileWebChromeClient(com.getcapacitor.Bridge bridge) {
            super(bridge);
        }

        @Override
        public void onPermissionRequest(final PermissionRequest request) {
            if (request == null) {
                return;
            }
            if (!isTrustedWebOrigin(request.getOrigin())) {
                request.deny();
                return;
            }

            String[] resources = request.getResources();
            if (resources == null || resources.length == 0) {
                request.deny();
                return;
            }

            Set<String> missingRuntimePermissions = new LinkedHashSet<>();
            for (String resource : resources) {
                if (
                    PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(resource) &&
                    !hasPermission(Manifest.permission.CAMERA)
                ) {
                    missingRuntimePermissions.add(Manifest.permission.CAMERA);
                } else if (
                    PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(resource) &&
                    !hasPermission(Manifest.permission.RECORD_AUDIO)
                ) {
                    missingRuntimePermissions.add(Manifest.permission.RECORD_AUDIO);
                }
            }

            if (missingRuntimePermissions.isEmpty()) {
                runOnUiThread(() -> {
                    try {
                        request.grant(resources);
                    } catch (IllegalStateException ignored) {
                        // Ignore stale request
                    }
                });
                return;
            }

            synchronized (pendingWebPermissionRequests) {
                pendingWebPermissionRequests.add(request);
            }

            if (!mediaPermissionPromptInFlight) {
                mediaPermissionPromptInFlight = true;
                mediaPermissionLauncher.launch(
                    missingRuntimePermissions.toArray(new String[0])
                );
            }
        }
    }
}
