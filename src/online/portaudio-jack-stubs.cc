// Weak JACK stubs for PortAudio archives built with JACK support on systems
// where libjack is not installed. Kaldi online tests do not exercise JACK I/O.

extern "C" {

__attribute__((weak)) int jack_activate(void*) { return -1; }
__attribute__((weak)) int jack_client_close(void*) { return 0; }
__attribute__((weak)) const char* jack_get_client_name(void*) { return ""; }
__attribute__((weak)) unsigned int jack_get_buffer_size(void*) { return 0; }
__attribute__((weak)) unsigned int jack_get_sample_rate(void*) { return 0; }
__attribute__((weak)) unsigned int jack_frame_time(void*) { return 0; }
__attribute__((weak)) int jack_deactivate(void*) { return 0; }
__attribute__((weak)) int jack_connect(void*, const char*, const char*) { return -1; }
__attribute__((weak)) int jack_port_disconnect(void*, void*) { return -1; }
__attribute__((weak)) int jack_port_connected(void*) { return 0; }
__attribute__((weak)) const char* jack_port_name(const void*) { return ""; }
__attribute__((weak)) int jack_port_name_size(void) { return 0; }
__attribute__((weak)) int jack_client_name_size(void) { return 0; }
__attribute__((weak)) unsigned int jack_port_get_latency(void*) { return 0; }
__attribute__((weak)) void* jack_port_get_buffer(void*, unsigned int) { return nullptr; }
__attribute__((weak)) int jack_port_unregister(void*, void*) { return 0; }
__attribute__((weak)) void jack_set_error_function(void (*)(const char*)) {}
__attribute__((weak)) int jack_set_process_callback(void*, int (*)(unsigned int, void*), void*) { return 0; }
__attribute__((weak)) int jack_set_sample_rate_callback(void*, int (*)(unsigned int, void*), void*) { return 0; }
__attribute__((weak)) int jack_set_xrun_callback(void*, int (*)(void*), void*) { return 0; }
__attribute__((weak)) void jack_on_shutdown(void*, void (*)(void*), void*) {}
__attribute__((weak)) void* jack_client_open(const char*, unsigned int, int*, ...) { return nullptr; }
__attribute__((weak)) void* jack_port_by_name(void*, const char*) { return nullptr; }
__attribute__((weak)) void** jack_get_ports(void*, const char*, const char*, unsigned long) { return nullptr; }
__attribute__((weak)) void* jack_port_register(void*, const char*, const char*, unsigned long, unsigned long) { return nullptr; }

}
