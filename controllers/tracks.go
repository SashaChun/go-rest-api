package controllers

import (
	"RESTfulAPI/models"
	"github.com/gin-gonic/gin"
	"net/http"
)

func GetAllTracks(context *gin.Context) {
	var tracks []models.Track
	artist := context.Query("artist")

	if artist != "" {
		models.DB.
			Where("artist ILIKE ?", "%"+artist+"%").
			Find(&tracks)
	} else {
		models.DB.Find(&tracks)
	}

	context.JSON(http.StatusOK, gin.H{"tracks": tracks})
}

func CreateTrack(context *gin.Context) {
	var input models.CreateBookInput
	if err := context.ShouldBindJSON(&input); err != nil {
		context.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	track := models.Track{Artist: input.Artist, Title: input.Title}
	models.DB.Create(&track)

	context.JSON(http.StatusOK, gin.H{"track": track})
}

func GetTrackById(context *gin.Context) {
	var track models.Track
	models.DB.Where("id = ?", context.Param("id")).First(&track)

	context.JSON(http.StatusOK, gin.H{"track": track})
}

func UpdateTrack(context *gin.Context) {
	var track models.Track
	if err := models.DB.First(&track, context.Param("id")).Error; err != nil {
		context.JSON(http.StatusNotFound, gin.H{"error": "track not found"})
		return
	}

	var input models.UpdateTrackInput
	if err := context.ShouldBindJSON(&input); err != nil {
		context.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if err := models.DB.Model(&track).Updates(input).Error; err != nil {
		context.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	context.JSON(http.StatusOK, gin.H{"track": track})
}

func DeleteTrack(context *gin.Context) {
	var track models.Track
	models.DB.Where("id = ?", context.Param("id")).First(&track)

	models.DB.Delete(&track)

	context.JSON(http.StatusOK, gin.H{"track": track})
}
