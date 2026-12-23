#pragma once

#include <SDL2/SDL.h>
#include <cstdint>
#include <string>

struct Display {
    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;
    SDL_Texture* texture = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;

    bool init(uint32_t w, uint32_t h, const std::string& title);
    void present(const uint8_t* rgba, int pitch_bytes);
    void set_title(const std::string& title);
    void destroy();
};
